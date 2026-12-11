///|
/// Handle to a decision variable inside `ProblemBuilder`.
#derive(Eq, Debug)
pub(all) struct Var {
  index : Int32
  name : String
}

///|
/// Single linear term `coeff * x_{var_idx}`.
#derive(Eq, Debug)
pub(all) struct LinTerm {
  var_idx : Int32
  coeff : Double
}

///|
/// Affine expression `sum_k coeff_k * x_{var_k} + constant`.
#derive(Eq, Debug)
pub(all) struct LinExpr {
  terms : Array[LinTerm]
  constant : Double
}

///|
/// Zero expression (`0.0`).
pub fn LinExpr::zero() -> LinExpr {
  { terms: [], constant: 0.0, }
}

///|
/// Constant affine expression.
pub fn LinExpr::const_val(c : Double) -> LinExpr {
  { terms: [], constant: c, }
}

///|
/// Unit variable expression `1.0 * v`.
pub fn LinExpr::from_var(v : Var) -> LinExpr {
  { terms: [{ var_idx: v.index, coeff: 1.0, }], constant: 0.0, }
}

///|
/// Scaled variable expression `coeff * v`.
pub fn LinExpr::term(v : Var, coeff : Double) -> LinExpr {
  if coeff == 0.0 {
    LinExpr::zero()
  } else {
    { terms: [{ var_idx: v.index, coeff, }], constant: 0.0, }
  }
}

///|
/// Sum of variables `v_0 + v_1 + ...`.
pub fn LinExpr::sum_vars(vars : Array[Var]) -> LinExpr {
  let terms : Array[LinTerm] = []
  for v in vars {
    terms.push({ var_idx: v.index, coeff: 1.0, })
  }
  { terms, constant: 0.0, }
}

///|
/// Weighted dot product `sum_k weights[k] * vars[k] + constant`.
pub fn LinExpr::dot(
  vars : Array[Var],
  weights : Array[Double],
  constant~ : Double = 0.0,
) -> LinExpr {
  let len = if vars.length() < weights.length() {
    vars.length()
  } else {
    weights.length()
  }
  let terms : Array[LinTerm] = []
  for k in 0..<len {
    if weights[k] != 0.0 {
      terms.push({ var_idx: vars[k].index, coeff: weights[k], })
    }
  }
  { terms, constant, }
}

///|
/// Add two affine expressions.
pub fn LinExpr::add(self : LinExpr, other : LinExpr) -> LinExpr {
  let terms = self.terms.copy()
  for t in other.terms {
    terms.push(t)
  }
  { terms, constant: self.constant + other.constant, }
}

///|
/// Subtract an affine expression `self - other`.
pub fn LinExpr::sub(self : LinExpr, other : LinExpr) -> LinExpr {
  let terms = self.terms.copy()
  for t in other.terms {
    terms.push({ var_idx: t.var_idx, coeff: -t.coeff, })
  }
  { terms, constant: self.constant - other.constant, }
}

///|
/// Multiply an affine expression by a scalar.
pub fn LinExpr::scale(self : LinExpr, factor : Double) -> LinExpr {
  if factor == 0.0 {
    return LinExpr::zero()
  }
  let terms : Array[LinTerm] = []
  for t in self.terms {
    terms.push({ var_idx: t.var_idx, coeff: t.coeff * factor, })
  }
  { terms, constant: self.constant * factor, }
}

///|
/// Add a scalar offset to an affine expression.
pub fn LinExpr::add_const(self : LinExpr, delta : Double) -> LinExpr {
  { terms: self.terms.copy(), constant: self.constant + delta, }
}

///|
/// Compact duplicate variable terms inside an affine expression by sorting
/// and summing identical `var_idx` entries.
pub fn LinExpr::compact(self : LinExpr) -> LinExpr {
  if self.terms.length() <= 1 {
    return self
  }
  let buf = self.terms.copy()
  let len = buf.length()
  // Insertion sort by var_idx
  for i in 1..<len {
    let key = buf[i]
    let mut k = i
    while k > 0 && buf[k - 1].var_idx > key.var_idx {
      buf[k] = buf[k - 1]
      k = k - 1
    }
    buf[k] = key
  }
  let merged : Array[LinTerm] = []
  let mut cur_idx = buf[0].var_idx
  let mut cur_coeff = buf[0].coeff
  for i in 1..<len {
    if buf[i].var_idx == cur_idx {
      cur_coeff = cur_coeff + buf[i].coeff
    } else {
      if cur_coeff.abs() > 1.0e-16 {
        merged.push({ var_idx: cur_idx, coeff: cur_coeff, })
      }
      cur_idx = buf[i].var_idx
      cur_coeff = buf[i].coeff
    }
  }
  if cur_coeff.abs() > 1.0e-16 {
    merged.push({ var_idx: cur_idx, coeff: cur_coeff, })
  }
  { terms: merged, constant: self.constant, }
}

///|
/// High-level typed modeling builder for convex quadratic programs with automatic
/// variable box-bound folding and `L1` / Huber epigraph lifting.
pub struct ProblemBuilder {
  var_names : Array[String]
  var_lower : Array[Double]
  var_upper : Array[Double]
  var_has_box : Array[Bool]
  p_triplets : Array[@csc.Triplet]
  q_terms : Array[LinTerm]
  mut obj_constant : Double
  a_triplets : Array[@csc.Triplet]
  row_lower : Array[Double]
  row_upper : Array[Double]
}

///|
/// Create an empty `ProblemBuilder`.
pub fn ProblemBuilder::new() -> ProblemBuilder {
  {
    var_names: [],
    var_lower: [],
    var_upper: [],
    var_has_box: [],
    p_triplets: [],
    q_terms: [],
    obj_constant: 0.0,
    a_triplets: [],
    row_lower: [],
    row_upper: [],
  }
}

///|
/// Current number of decision variables (including any epigraph slack variables).
pub fn ProblemBuilder::num_vars(self : ProblemBuilder) -> Int32 {
  self.var_names.length()
}

///|
/// Add a scalar decision variable with optional `[lower, upper]` box bounds.
pub fn ProblemBuilder::add_var(
  self : ProblemBuilder,
  name~ : String = "",
  lower~ : Double = -inf_bound,
  upper~ : Double = inf_bound,
) -> Var {
  let idx = self.var_names.length()
  let label = if name == "" { "x\{idx}" } else { name }
  self.var_names.push(label)
  self.var_lower.push(lower)
  self.var_upper.push(upper)
  self.var_has_box.push(lower > -inf_bound || upper < inf_bound)
  { index: idx, name: label, }
}

///|
/// Add an array of `count` decision variables sharing uniform `[lower, upper]` bounds.
pub fn ProblemBuilder::add_vars(
  self : ProblemBuilder,
  count : Int32,
  prefix~ : String = "x",
  lower~ : Double = -inf_bound,
  upper~ : Double = inf_bound,
) -> Array[Var] {
  let out : Array[Var] = []
  for k in 0..<count {
    out.push(self.add_var(name="\{prefix}_\{k}", lower~, upper~))
  }
  out
}

///|
/// Add an upper-triangular entry to `P` in `0.5 * x^T P x`:
/// - If `vi == vj`, adds `0.5 * p_ij * x_i^2` to the objective (`P_{i,i} += p_ij`).
/// - If `vi != vj`, adds `p_ij * x_i * x_j` to the objective (`P_{min,max} += p_ij`).
pub fn ProblemBuilder::add_p_entry(
  self : ProblemBuilder,
  vi : Var,
  vj : Var,
  p_ij : Double,
) -> Unit {
  if p_ij == 0.0 {
    return
  }
  let (r, c) = if vi.index <= vj.index {
    (vi.index, vj.index)
  } else {
    (vj.index, vi.index)
  }
  self.p_triplets.push(@csc.Triplet::new(r, c, p_ij))
}

///|
/// Add `weight * v` to the linear objective `q^T x`.
pub fn ProblemBuilder::add_linear_cost(
  self : ProblemBuilder,
  v : Var,
  weight : Double,
) -> Unit {
  if weight != 0.0 {
    self.q_terms.push({ var_idx: v.index, coeff: weight, })
  }
}

///|
/// Add an affine expression `expr` directly to the objective.
pub fn ProblemBuilder::add_expr_cost(
  self : ProblemBuilder,
  expr : LinExpr,
) -> Unit {
  for t in expr.terms {
    if t.coeff != 0.0 {
      self.q_terms.push(t)
    }
  }
  self.obj_constant = self.obj_constant + expr.constant
}

///|
/// Add `0.5 * weight * (expr)^2` (`weight >= 0`) to the objective, automatically
/// expanding quadratic cross-terms into `P`, linear cross-terms into `q`, and
/// constant offset `0.5 * weight * c^2`.
pub fn ProblemBuilder::add_squared_expr(
  self : ProblemBuilder,
  expr : LinExpr,
  weight~ : Double = 1.0,
) -> Unit {
  if weight == 0.0 {
    return
  }
  let comp = expr.compact()
  let k = comp.terms.length()
  for a in 0..<k {
    let ta = comp.terms[a]
    // Diagonal: 0.5 * weight * (c_a^2) * x_a^2 => P_{a,a} += weight * c_a^2
    self.p_triplets.push(
      @csc.Triplet::new(ta.var_idx, ta.var_idx, weight * ta.coeff * ta.coeff),
    )
    // Strict upper cross terms: 0.5 * weight * 2 * c_a * c_b * x_a * x_b => P_{a,b} += weight * c_a * c_b
    for b in (a + 1)..<k {
      let tb = comp.terms[b]
      self.p_triplets.push(
        @csc.Triplet::new(ta.var_idx, tb.var_idx, weight * ta.coeff * tb.coeff),
      )
    }
    // Linear cross-term with constant: 0.5 * weight * 2 * const * c_a * x_a = weight * const * c_a * x_a
    if comp.constant != 0.0 {
      self.q_terms.push({
        var_idx: ta.var_idx,
        coeff: weight * comp.constant * ta.coeff,
      })
    }
  }
  self.obj_constant = self.obj_constant +
    0.5 * weight * comp.constant * comp.constant
}

///|
/// Add Tikhonov `L2` regularization `0.5 * weight * sum_k vars[k]^2`.
pub fn ProblemBuilder::add_l2_reg(
  self : ProblemBuilder,
  vars : Array[Var],
  weight : Double,
) -> Unit {
  if weight == 0.0 {
    return
  }
  for v in vars {
    self.p_triplets.push(@csc.Triplet::new(v.index, v.index, weight))
  }
}

///|
/// Add a two-sided linear range constraint `lower <= expr <= upper`.
/// Shifts `expr.constant` out of the bounds automatically.
pub fn ProblemBuilder::add_range(
  self : ProblemBuilder,
  expr : LinExpr,
  lower : Double,
  upper : Double,
) -> Int32 {
  let comp = expr.compact()
  let row_idx = self.row_lower.length()
  for t in comp.terms {
    self.a_triplets.push(@csc.Triplet::new(row_idx, t.var_idx, t.coeff))
  }
  let adj_l = if lower <= -inf_bound {
    -inf_bound
  } else {
    lower - comp.constant
  }
  let adj_u = if upper >= inf_bound { inf_bound } else { upper - comp.constant }
  self.row_lower.push(adj_l)
  self.row_upper.push(adj_u)
  row_idx
}

///|
/// Add an equality constraint `expr == rhs`.
pub fn ProblemBuilder::add_eq(
  self : ProblemBuilder,
  expr : LinExpr,
  rhs : Double,
) -> Int32 {
  self.add_range(expr, rhs, rhs)
}

///|
/// Add an upper-bounded inequality `expr <= upper`.
pub fn ProblemBuilder::add_le(
  self : ProblemBuilder,
  expr : LinExpr,
  upper : Double,
) -> Int32 {
  self.add_range(expr, -inf_bound, upper)
}

///|
/// Add a lower-bounded inequality `expr >= lower`.
pub fn ProblemBuilder::add_ge(
  self : ProblemBuilder,
  expr : LinExpr,
  lower : Double,
) -> Int32 {
  self.add_range(expr, lower, inf_bound)
}

///|
/// Add an `L1` absolute-value penalty `weight * |expr|` (`weight >= 0`) via
/// epigraph lifting (`t >= 0`, `expr - t <= 0`, `-expr - t <= 0`), returning `t`.
pub fn ProblemBuilder::add_l1_penalty(
  self : ProblemBuilder,
  expr : LinExpr,
  weight : Double,
) -> Var {
  let t = self.add_var(lower=0.0)
  let t_expr = LinExpr::from_var(t)
  let _ = self.add_le(expr.sub(t_expr), 0.0)
  let _ = self.add_le(LinExpr::zero().sub(expr).sub(t_expr), 0.0)
  self.add_linear_cost(t, weight)
  t
}

///|
/// Add a smooth-robust Huber penalty `weight * huber_delta(expr)` (`weight >= 0`,
/// `delta > 0`) via convex QP epigraph lifting:
/// `min_{u, t >= 0} weight * (0.5 * u^2 + delta * t)` subject to `-t <= expr - u <= t`.
pub fn ProblemBuilder::add_huber_penalty(
  self : ProblemBuilder,
  expr : LinExpr,
  delta : Double,
  weight~ : Double = 1.0,
) -> (Var, Var) {
  let u = self.add_var()
  let t = self.add_var(lower=0.0)
  self.add_p_entry(u, u, weight)
  self.add_linear_cost(t, weight * delta)
  let u_expr = LinExpr::from_var(u)
  let t_expr = LinExpr::from_var(t)
  let resid = expr.sub(u_expr)
  let _ = self.add_le(resid.sub(t_expr), 0.0)
  let _ = self.add_le(LinExpr::zero().sub(resid).sub(t_expr), 0.0)
  (u, t)
}

///|
/// Compile the modeled problem into a validated `(QpProblem, obj_constant)`.
pub fn ProblemBuilder::build(
  self : ProblemBuilder,
) -> Result[(QpProblem, Double), OsqpError] {
  let n = self.var_names.length()
  let q = Array::make(n, 0.0)
  for t in self.q_terms {
    q[t.var_idx] = q[t.var_idx] + t.coeff
  }

  let all_a_triplets = self.a_triplets.copy()
  let all_l = self.row_lower.copy()
  let all_u = self.row_upper.copy()
  for j in 0..<n {
    if self.var_has_box[j] {
      let r = all_l.length()
      all_a_triplets.push(@csc.Triplet::new(r, j, 1.0))
      all_l.push(self.var_lower[j])
      all_u.push(self.var_upper[j])
    }
  }
  let m = all_l.length()

  let p_mat = match @csc.CscMatrix::from_triplets(n, n, self.p_triplets) {
    Ok(mat) => mat
    Err(_) =>
      return Err(InvalidProblemDimension("Failed to assemble sparse P matrix"))
  }
  let a_mat = match @csc.CscMatrix::from_triplets(m, n, all_a_triplets) {
    Ok(mat) => mat
    Err(_) =>
      return Err(InvalidProblemDimension("Failed to assemble sparse A matrix"))
  }
  match QpProblem::new(p_mat, q, a_mat, all_l, all_u) {
    Ok(prob) => Ok((prob, self.obj_constant))
    Err(e) => Err(e)
  }
}

///|
/// Build and solve the modeled QP in one call, adding `obj_constant` back to
/// `Solution.info.obj_val` when optimal.
pub fn ProblemBuilder::solve(
  self : ProblemBuilder,
  settings~ : Settings = Settings::default(),
) -> Result[Solution, OsqpError] {
  let (prob, offset) = match self.build() {
    Ok(pair) => pair
    Err(e) => return Err(e)
  }
  let ws = match Workspace::setup(prob, settings~) {
    Ok(w) => w
    Err(e) => return Err(e)
  }
  let sol = ws.solve()
  if sol.info.status == Solved ||
    sol.info.status == SolvedInaccurate ||
    sol.info.status == MaxIterReached {
    Ok({ ..sol, info: { ..sol.info, obj_val: sol.info.obj_val + offset, }, })
  } else {
    Ok(sol)
  }
}
