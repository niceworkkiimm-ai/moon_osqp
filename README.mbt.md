# `moon_osqp` —— 纯 MoonBit 凸二次规划（Convex QP）与序列二次规划（SQP）求解器

> 🌐 **在线实时交互可视化实验室（纯浏览器运行，零后端）**：<https://niceworkkiimm-ai.github.io/moon_osqp/>
> 📦 **官方包仓库 (`mooncakes.io`)**：<https://mooncakes.io/docs/niceworkkiimm-ai/moon_osqp>

`moon_osqp` 是一个**零外部 FFI 依赖**、支持 `wasm-gc` / `wasm` / `js` / `native` 全后端的凸二次规划（Convex Quadratic Programming）与非线性约束序列二次规划（Sequential Quadratic Programming, SQP）数值优化库。核心算法参考工业界标准求解器 [OSQP](https://github.com/osqp/osqp)（算子分裂 ADMM）与 [QDLDL](https://github.com/osqp/qdldl)（准定稀疏 $LDL^T$ 分解），针对带线性等式与区间不等式约束的凸二次规划问题进行原生 MoonBit 实现：

$$
\begin{aligned}
\min_{x \in \mathbb{R}^n} \quad & \frac{1}{2} x^T P x + q^T x \\
\text{s.t.} \quad & l \le A x \le u
\end{aligned}
$$

其中 $P \in \mathbb{S}_+^n$ 为对称半正定稀疏矩阵（CSC 上三角存储），$A \in \mathbb{R}^{m \times n}$ 为稀疏约束矩阵，$l, u \in (\mathbb{R} \cup \{\pm\infty\})^m$ 同时覆盖等式（$l_i = u_i$）、单侧不等式、双侧区间与自由约束。

---

## 核心特性与 `v0.2.0` 新增亮点

1. **完整 OSQP 稀疏数值流水线**：
   - `csc`：稀疏 CSC 压缩列矩阵、COO 三元组去重累加、Gustavson 稀疏矩阵乘法、George-Liu 伪外围点 Reverse Cuthill-McKee（RCM）带宽缩减重排；
   - `qdldl`：消去树（`etree`）一次性符号分析 + **零堆分配**准定 $K = LDL^T$ 数值重分解 + 半正定动态主元正则化 + 迭代精化（Iterative Refinement）；
   - 核心求解层：改进 Ruiz 无穷范数行列均衡预处理、过松弛（$\alpha \in (0, 2)$）ADMM 算子分裂、等式/不等式分层步长与自适应 $\rho$ 更新、活跃集解抛光（Polishing，将精度提升至 $10^{-12} \sim 10^{-16}$ 机器精度）。
2. **零符号重分析的在线矩阵与参数更新（`v0.2.0` 新增）**：
   - 除 `update_q` 与 `update_bounds` 零重分解热启动外，`v0.2.0` 新增 **`Workspace::update_p`、`Workspace::update_a`、`Workspace::update_pa`**，在固定稀疏结构下通过预计算索引表原地更新 KKT 非零元并直接复用消去树完成数值分解，适配时变线性化 LTV-MPC 与外层迭代求解器。
3. **阻尼 BFGS 非线性约束序列二次规划（`sqp` 包，`v0.2.0` 新增）**：
   - 基于 Powell 阻尼 BFGS 拟牛顿 Hessian 近似、二阶中心差分自动求导与 $L_1$ 精确罚函数 Armijo 回溯线搜索，复用单个 `moon_osqp::Workspace`（`update_pa`）求解一般非线性平滑约束规划 $\min f(x) \;\text{s.t.}\; l_g \le g(x) \le u_g,\; x_{\min} \le x \le x_{\max}$（精确通过非线性圆盘 Rosenbrock 与 Hock-Schittkowski `HS71` 标准测试）。
4. **独立数学证书审计（Zero-Trust Verification）**：
   - 最优解独立 KKT 审计（`verify_kkt`）：在未缩放原始问题上校验原始可行性、驻点残差 $\|Px + q + A^T y\|_\infty$、法锥符号一致性、互补松弛与 Wolfe 对偶间隙；
   - 不可行/无界 Farkas 证书提取与独立校验（`verify_primal_certificate` / `verify_dual_certificate`）。
5. **高层建模、标准格式互操作与浏览器交互实验室**：
   - `ProblemBuilder` 类型安全建模 DSL（自动展开平方残差项、变量盒约束折叠、$L_1$ 绝对值与 Huber 鲁棒损失上镜图提升）；
   - `io` 包支持 **Maros-Meszaros 标准 `.qps` / `.mps`**（兼容 Fortran `D` 指数、`QMATRIX`、`RANGES`、`BOUNDS`）双向读写与 JSON 差分结果导出；
   - 开箱即用领域包：`mpc`（滚动时域控制）、`portfolio`（均值-方差与 $L_1$ 换手有效前沿）、`regression`（稀疏 LASSO、单调样条去噪、对偶核 SVM）、`sqp`（非线性约束规划）与 `web_bridge`（纯 MoonBit ESM 浏览器可视化引擎）。

---

## 包结构一览

| 包路径 | 说明 |
| --- | --- |
| `niceworkkiimm-ai/moon_osqp` | 核心求解器（`Workspace`、在线 `update_pa`、Ruiz 预处理、ADMM、Polishing、独立 KKT/Farkas 校验器、`ProblemBuilder` DSL） |
| `niceworkkiimm-ai/moon_osqp/csc` | 稀疏 CSC 矩阵运算、COO 组装、对称上三角校验与 RCM 图带宽重排 |
| `niceworkkiimm-ai/moon_osqp/qdldl` | 消去树符号分析、零分配准定 $LDL^T$ 数值分解与 KKT $P / A / \rho$ 原地更新器 |
| `niceworkkiimm-ai/moon_osqp/sqp` | 基于 Powell 阻尼 BFGS 与 $L_1$ 精确罚函数的序列二次规划（SQP）非线性约束求解器 |
| `niceworkkiimm-ai/moon_osqp/io` | 标准 Maros-Meszaros `.qps` 解析/导出器与 JSON 差分序列化 |
| `niceworkkiimm-ai/moon_osqp/mpc` | 线性状态空间滚动时域控制器（`MpcController`）与移位原始-对偶热启动闭环仿真 |
| `niceworkkiimm-ai/moon_osqp/portfolio` | 马科维茨均值-方差、行业暴露限额与 $L_1$ 换手惩罚投资组合优化 |
| `niceworkkiimm-ai/moon_osqp/regression` | 稀疏 LASSO 回归、单调二阶差分样条去噪与对偶线性/RBF 核 SVM |
| `niceworkkiimm-ai/moon_osqp/web_bridge` | 零 FFI 浏览器端 ESM 导出桥，驱动 `web/index.html` 四合一实时交互实验室 |
| `cmd/main` | 四大领域展示、消融基准测试（`--bench`）与 30 用例差分导出（`--diff-json`） |
| `cmd/qps_demo` | 独立最小可运行的 Maros-Meszaros `HS35` `.qps` 求解与 KKT 校验示例 |

---

## 安装与快速上手

在已有 MoonBit 项目中添加依赖：

```bash
moon add niceworkkiimm-ai/moon_osqp
```

### 1. 使用 `ProblemBuilder` DSL 求解带约束凸二次规划与独立 KKT 校验

以下示例（同时作为 `moon test` 可执行文档测试运行）求解经典 OSQP 基准问题 $\min \frac{1}{2}(4x_0^2 + 2x_0 x_1 + 2x_1^2) + x_0 + x_1$，受限于 $x_0 + x_1 = 1,\; 0 \le x_0, x_1 \le 0.7$（解析最优解 $x^* = [0.3, 0.7],\; f^* = 1.88$）：

```mbt check
///|
test "readme quickstart: ProblemBuilder and independent KKT verification" {
  let b = @moon_osqp.ProblemBuilder::new()
  let x0 = b.add_var(name="x0", lower=0.0, upper=0.7)
  let x1 = b.add_var(name="x1", lower=0.0, upper=0.7)

  b.add_p_entry(x0, x0, 4.0)
  b.add_p_entry(x0, x1, 1.0)
  b.add_p_entry(x1, x1, 2.0)
  b.add_linear_cost(x0, 1.0)
  b.add_linear_cost(x1, 1.0)
  let _ = b.add_eq(@moon_osqp.LinExpr::sum_vars([x0, x1]), 1.0)

  let (prob, _) = match b.build() {
    Ok(pair) => pair
    Err(_) => panic()
  }
  let ws = match @moon_osqp.Workspace::setup(prob) {
    Ok(w) => w
    Err(_) => panic()
  }
  let sol = ws.solve()
  assert_eq(sol.info.status, @moon_osqp.Solved)
  assert_true((sol.x[0] - 0.3).abs() < 1.0e-8)
  assert_true((sol.x[1] - 0.7).abs() < 1.0e-8)
  assert_true((sol.info.obj_val - 1.88).abs() < 1.0e-8)

  // 不信任求解器内部状态，直接在原始问题上独立审计 KKT 条件与对偶间隙
  let audit = @moon_osqp.verify_kkt(prob, sol.x, sol.y, tol=1.0e-6)
  assert_true(audit.valid)
  assert_true(audit.duality_gap < 1.0e-10)
}
```

### 2. 直接传入稠密或稀疏 CSC 矩阵求解（含 Farkas 不可行证书检验）

```mbt check
///|
test "readme quickstart: Farkas primal infeasibility witness" {
  // x0 + x1 >= 3.0 与 x0 <= 1.0, x1 <= 1.0 矛盾，自动提取 Farkas 不可行证书 dy
  let sol = match
    @moon_osqp.solve_dense_qp(
      2,
      3,
      [2.0, 0.0, 0.0, 2.0],
      [1.0, -1.0],
      [1.0, 1.0, 1.0, 0.0, 0.0, 1.0],
      [3.0, -@moon_osqp.inf_bound, -@moon_osqp.inf_bound],
      [@moon_osqp.inf_bound, 1.0, 1.0],
    ) {
    Ok(s) => s
    Err(_) => panic()
  }
  assert_eq(sol.info.status, @moon_osqp.PrimalInfeasible)
  assert_true(sol.certificate is Some(@moon_osqp.PrimalCertificate(_)))
}
```

---

## 本地复现、浏览器构建与 `SciPy` 差分验证

克隆仓库后可执行以下完整验证流程：

```bash
# 1. 全后端（wasm / wasm-gc / js / native）零警告静态检查
moon check --deny-warn --target all

# 2. 运行全部单元、边界、非线性 SQP、随机合成 KKT 真值属性与 README 文档测试
moon test

# 3. 运行最小可运行示例：解析并求解 Maros-Meszaros HS35 标准 QPS 基准
moon run cmd/qps_demo

# 4. 运行四大领域综合展示（MPC + 马科维茨组合 + RBF 核 SVM + HS71 非线性 SQP）与消融基准测试
moon run cmd/main

# 5. 构建浏览器交互可视化页面（输出至 web/web_bridge.js，使用任意静态 HTTP 服务打开 web/index.html）
moon build web_bridge --target js --release

# 6. 运行跨语言差分测试套件（与 Python NumPy + SciPy SLSQP 独立比对 30 个标准/病态/不可行/在线更新/非线性 SQP 算例）
python scripts/diff_verify_scipy.py
```

---

## 验证与基准实测摘要

- **跨语言差分测试（`scripts/diff_verify_scipy.py`，共 30 组用例）**：
  - 覆盖 `OSQP Canonical`、无约束 SPD、Maros-Meszaros 标准集（`HS21`、`HS35`、`HS76`、`ZECEVIC2`、`QPTEST`）、秩亏半正定 QP、$10^6$ 病态对角缩放 QP、零 Hessian 纯线性规划、马科维茨换手组合、10 点单调样条、在线 `update_pa` 矩阵热更新、2 组 Farkas 原始不可行、1 组 Farkas 对偶无界射线、12 组随机凸 QP，以及 **2 组非线性约束 SQP（圆盘 Rosenbrock 与 Hock-Schittkowski `HS71`）**；
  - **30 / 30 全部通过**，其中 `HS21` / `HS35` / `HS76` / `QPTEST` 经解抛光后与 `SciPy` 目标值相对误差为 **$0.00 \sim 3.31 \times 10^{-16}$**，非线性 `SQP` 目标值相对误差为 **$6.46 \times 10^{-15} \sim 1.19 \times 10^{-12}$**。
- **MPC 滚动时域热启动消融测试（40 控制步，时域 $N=15$，47 变量 / 92 约束）**：
  - 仅在初始化阶段执行 1 次消去树符号分析与 $LDL^T$ 分解，40 个控制周期全程 **0 次矩阵重分解**；
  - 移位原始-对偶热启动将累计 ADMM 迭代次数从冷启动 `2110` 次降至 `1490` 次（降低 **29.4%**），双积分器场景（$N=12$，25 步）累计仅需 `850` 次迭代，全部控制步均通过独立 KKT 校验。

---

## 开源合规与上游致谢

本项目采用 **Apache License 2.0** 开源许可证发布（详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)）。

| 参考上游项目 | 来源链接 | 上游许可证 | 参考范围说明 |
| --- | --- | --- | --- |
| `osqp/osqp` (v0.6.3) | <https://github.com/osqp/osqp> | Apache-2.0 | Ruiz 行列无穷范数均衡、过松弛 ADMM 分裂方程、自适应 $\rho$ 准则、Farkas 不可行判据与活跃集解抛光理论 |
| `osqp/qdldl` (v0.1.7) | <https://github.com/osqp/qdldl> | Apache-2.0 | 对称上三角消去树（`etree`）与准定 $K = LDL^T$ 数值分解算法 |

`moon_osqp` 全量代码均使用纯 MoonBit 从零编写（零 C/JS FFI），并在原算法内核之上新增了独立 KKT/Farkas 数学证书校验器、阻尼 BFGS 非线性 `sqp` 求解器、类型安全 `ProblemBuilder` DSL、Maros-Meszaros `.qps` 解析/导出器、`mpc` / `portfolio` / `regression` 领域模块与零后端浏览器交互可视化实验室。
