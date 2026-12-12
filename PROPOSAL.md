# moon_osqp 项目申报书

## 基本信息

- 项目名称：`moon_osqp`
- 参赛者：`niceworkkiimm-ai`（`<请补充真实姓名>`）
- 联系方式：`<请填写手机号或常用邮箱>`
- GitHub 仓库：`https://github.com/niceworkkiimm-ai/moon_osqp`
- 方向：数值优化 / 凸二次规划求解库（参考 `osqp/osqp` 与 `osqp/qdldl` 用纯 MoonBit 重写）

## 项目简介与选题原因

之前翻 `mooncakes.io` 的优化和控制类包时发现：线性规划与混合整数规划有 `Freon793/moonopt`，无约束非线性优化有 `qchen-fdii-cardc/nlopt4m`，运动控制有 `moonbitstack/moonmcl`，但带线性约束的凸二次规划（Convex QP）一直空着。实际写控制、组合优化或带约束回归时，目标函数几乎都带二次项 $\frac{1}{2}x^T P x + q^T x$ 和区间约束 $l \le Ax \le u$，纯线性求解器解不了。

所以打算做 `moon_osqp`：参考 C 语言的 OSQP（算子分裂 ADMM）和 QDLDL（准定稀疏 $LDL^T$ 分解），写一个零 FFI 的纯 MoonBit 凸二次规划求解库，保证 `native`、`wasm-gc`、`wasm`、`js` 都能直接跑，不需要配 C 工具链。

## 使用场景

1. **线性模型预测控制（MPC）**：离散系统 $x_{k+1} = A_d x_k + B_d u_k$ 在执行器饱和、变化率限幅和状态安全边界下做滚动时域跟踪。控制周期里 $P, A$ 的稀疏结构不变，只改参考目标 $q$ 和当前状态边界，初始化分解一次 KKT 矩阵，后面每拍直接把上一拍的轨迹平移一位做热启动（实测 40 步弹簧阻尼闭环可减少约 29% 迭代次数）。
2. **马科维茨均值-方差与换手约束组合优化**：在满仓、行业权重上限和单资产上下界下最小化 $\gamma w^T \Sigma w - \mu^T w + \lambda \|w - w_0\|_1$。通过辅助变量把 $L_1$ 换手成本拆成线性约束，扫一组风险厌恶系数就能画出有效前沿。
3. **带约束统计回归与核 SVM**：例如单调二阶差分样条去噪（约束 $x_0 \le x_1 \le \dots \le x_{n-1}$）、带上下界的 LASSO 回归，以及软间隔对偶核 SVM（$\min \frac{1}{2}\alpha^T (YKY)\alpha - \mathbf{1}^T\alpha,\; y^T\alpha=0,\; 0 \le \alpha_i \le C$）。

## 实现路径、交付内容与边界

选 ADMM + 准定 $LDL^T$ 而不是内点法或有效集法，主要是考虑嵌入式与 Wasm 场景下需要稳定热启动：内点法每一步都在变 KKT 矩阵数值，很难复用上一拍的解；OSQP 的稀疏结构固定，改 $q, l, u$ 不用重分解，改步长 $\rho$ 也只需要复用消去树做原地数值更新，而且能直接从发散方向拿到 Farkas 不可行证明。

准备交付的功能按包拆分：
- `csc`：CSC 压缩列矩阵、COO 三元组去重累加、对称上三角检查、稀疏矩阵乘法，以及 George-Liu RCM 带宽重排。
- `qdldl`：消去树（`etree`）符号分析、预分配工作区的准定 $LDL^T$ 数值分解、半正定动态主元正则化和迭代精化。
- 核心求解器：Ruiz 行列无穷范数缩放、过松弛 ADMM 主循环、等式/不等式分层自适应 $\rho$、活跃集解抛光（Polishing，把精度拉到 $10^{-10}$ 以下）、Farkas 原始/对偶不可行证书提取，以及不依赖求解器内部状态的独立 KKT / 证书校验函数。
- 建模与示例：`ProblemBuilder` 建模接口（支持平方项自动展开、$L_1$ 与 Huber 损失转换）、Maros-Meszaros `.qps` 读写与 JSON 导出、`mpc` / `portfolio` / `regression` 三个示例包和 CLI；另附随机合成 KKT 真值测试及与 Python `SciPy` 对照的 25 组差分脚本（覆盖 `HS21`、`HS35`、`QPTEST` 等标准题）。

明确不做的部分：
- 不处理非凸二次规划（$P$ 存在负特征值），构造阶段对明显非半正定输入直接报错；
- 不封装 SuiteSparse / MKL / OSQP-C 等原生 C 库，保持全后端零 FFI；
- 不扩展到半定规划（SDP）或通用非线性规划。

## 参考来源与开源说明

- 参考上游：
  - `osqp/osqp`（https://github.com/osqp/osqp ，参考 v0.6.3，Apache-2.0）
  - `osqp/qdldl`（https://github.com/osqp/qdldl ，参考 v0.1.7，Apache-2.0）
- 本项目采用 **Apache-2.0** 许可证，仓库根目录附 `LICENSE` 与 `NOTICE`。
- 实现上不是逐行直译 C 代码：C 原版里大量用裸指针工作区和编译期宏开关，在 MoonBit 里拆成了不可变的符号结构 `SymbolicLdl` 和可复用的数值缓冲 `QdldlWorkspace`，求解状态和不可行证书用代数类型 `SolveStatus` / `InfeasibilityCertificate` 表达，并补上了 C 原版没有的独立 KKT 校验器、`.qps` 解析器和建模接口。
