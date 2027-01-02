# 动态物种迁移到 mol

定容气体、有限库存、表面吸附物和显式空位在求解器中各占一个 mol 槽位。定压气体原来就用 mol。温度仍用 K，压力仍用 Pa。固定浴和消元空位没有槽位。

新增的[体相实例](bulk.md)也按 mol 积分。体积可以固定，也可以随时间或组成变化。物种槽位可用
`state_index(r, :A; instance=:fine)` 查询。下表的完整气相浓度表要求适用于旧接口。
新式实例允许省略初值为零的溶质。`Dynamic(:W)` 要求显式填写 W，即使初值为零。
`Reservoir` 的累计交换量另占一行，允许为负，不属于动态物种槽位。
设定 `total_volume` 后，气体占据扣除其余体相后的剩余容积。
体积变化时直接用 `concentration` 查询即时浓度，切勿对 mol 方程额外扣减稀释项。

## 选择输入和体积

原有 `initial_state` → `build_problem` 或 `simulate` 调用继续使用下表的单位。直接传入 `initial_state` 的返回值，保留它携带的温压信息。切勿在这些调用前再次乘体积。

| 对象 | 高层初值 | 求解器中的量 |
|---|---|---|
| 定容气体 | 完整的 `Dict("A"=>cA, ...)`，mol/m³ | `Vg*cA` |
| 定压气体 | `Dict("n_A"=>nA, ...)`，mol | `nA` |
| 有限库存 | `inventories`，mol/m³ 参考体积 | `Vref*x` |
| 表面 | `coverages`，位点分数 | `A*site_density*θ/sites` |

`BatchReactor` 和 `Interfaces.couple` 的 `volume`、`reference_volume` 都用 m³。参考体积缺省为 1 m³。定容气体缺省使用参考体积。
两者均省略时，`state_layout(r).normalized` 为真，原始量对应归一化计算箱。解释实际总量前需提供物理尺度。
按比例缩放有表面的反应箱时，同时传入 `volume=V, reference_volume=V` 并保持 `area_per_volume` 不变。实例面积等于面积密度乘参考体积。

用 `amounts`、`concentrations`、`mole_fractions`（或 `X`）、`mass_fractions`（或 `Y`）之一指定气相组成。质量分数按 `Yᵢ/Mᵢ` 归一化。
分数需要温压和体积才能转换为 mol。定压下，分数或浓度输入需显式给初始 `volume`，已知 mol 时可直接用状态方程推导体积。
已给的初始体积或压力须与状态方程一致。气体常数由机理指定，不能用 `params` 覆盖成不同的值。负值、非有限值、冲突输入和不完整的直接浓度表会报错。

## 读取物理量

```julia
r = BatchReactor(mech; volume=0.002, reference_volume=0.002)
u0 = initial_state(r; temperature=298.15, concentrations=Dict("A"=>50., "B"=>0.))
sol = simulate(r, (0.,2.); u0)
n = amount(sol, :A)
c = concentration(sol, :A)
x = inventory(sol, :A)
X = mole_fraction(sol, :A)
V = volume(sol; t=1.)
```

查询默认返回各保存时刻的值，`t` 取单个插值时刻。计算 `mass_fraction` 需要全部气体的正分子量。
重名时用 `phase`、`instance` 指明物种，例如 `coverage(sol,:CO; instance=:pt1)`。
表面的 `concentration` 用 mol/m²，`inventory` 对所有物种都按参考体积报告 mol/m³。
有限库存只有参考库存。保留完整状态供物理查询，使用 `save_idxs` 保存子集的解会被拒绝。
原来的 `surface_coverages`、`vacancy_concentration` 和 `diagnostics` 仍按原单位返回。
界面每面积通量乘面积，每参考体积进度乘参考体积，各换算一次。

## 迁移底层调用

```julia
sys = extract_system(r)
layout = state_layout(sys)
a = only(s for s in layout.slots if s.kind === :gas && s.species == "A")
i = state_index(sys, "A")
@assert i == a.index && a.unit === :mol
@assert first(sol.u)[i] == 0.1
raw = Dict(s.variable => u0[s.species]*layout.volume for s in layout.slots)
prob = ODEProblem(sys, raw, (0.,2.))
```

上例是定容纯气体。直接调用 MTK 时，给原始符号传 mol，并另行提供模型要求的温压、参数和界面状态。
`slots` 按 MTK 实际顺序列出动态物种，每项含相、实例、物种名和符号。
用 `isdefined(ChemMechSim, :state_layout)` 探测接口。避免从版本、名字前缀、声明顺序或 `state_basis` 推测单位。
无命名冲突时 `sys.n_A` 是原始量，`sys.A`、`sys.X_A`、`sys.Y_A` 是观察量。发生冲突时以布局和物理查询为准。

- 回调和插值向量都按 mol 索引。2 L 箱内 50 mol/m³ 对应 0.1 mol。用 `u[i]/V > 25` 判断浓度，用 `integrator.u[i] = V*25` 写回 0.05 mol。给定 mol 的增量直接相加。定压时使用事件时刻的 `V = R*T*sum(n)/P`。可运行 `julia --project=. examples/demos/mol_state.jl` 检查跳变前后。
- 重启前按旧系统的物理身份解码，按上表转换，再按新布局重排。温压另行复制。旧向量不能原样载入。
- `simulate` 和 `build_problem` 的 `abstol` 接受标量、实际槽位顺序的向量或分层设置，例如 `(default=1e-10, phase=Dict(:gas=>1e-12), species=Dict(:A=>1e-14))`。物种优先，重名用 `(:phase,:instance,"A")` 三元组。定容浓度容差乘气体体积，库存容差乘参考体积，温压和定压 mol 容差不变。负值阈值使用同样换算。原始容差传 `abstol_basis=:mol`。两种入口的默认值一致，原有纯气相为 1e-6，含界面为 1e-18，均按上述规则换算。`solve(prob, alg)` 继承问题中的容差。若在 `solve` 中显式指定 `abstol`，它将以原始求解器单位覆盖问题的设置，可先用 `solver_abstol(r,tol)` 展开。
- 新式体相的默认绝对容差为 1e-12 mol/m³，构造问题时按各实例初始体积换算成 mol，积分中保持不变。手动换算时用 `solver_abstol(r,tol; initial_volumes=u0.volumes)`。外库累计交换量的容差直接用 mol。
- 固定几何下，令 D 为上表的对角换算矩阵。新 Jacobian 为 `D*J*inv(D)`，状态 VJP 为 `inv(D)'*J'*D'*λ`。对不影响 D 的参数，参数导数左乘 D。计算浓度目标时要除体积，几何、初值或观测量依赖参数时要对整个映射求导。分块稀疏 Jacobian 和参数 VJP 保持原适用范围。

## Catalyst

`import_from_catalyst(rn)` 默认沿用数值质量作用律。使用 `rate_convention=:catalyst` 时按网络的组合因子设置处理整数计量数。
当组合因子开启，`2X + Y → 3X` 在 k=1、浓度 2 和 3 mol/m³ 下，两种约定的体积进度分别为 12 和 6 mol/(m³·s)。在 2 m³ 箱中对应 24 和 12 mol/s。
