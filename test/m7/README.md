# Cantera 气相与表面机理对照

[铂壁面](../../examples/interfaces/cantera_batch.jl)和[多粒径颗粒](../../examples/interfaces/cantera_particles.jl)示例直接读取[机理目录](../../examples/mechanism/)中的原始 YAML。
常规 Julia 测试覆盖相选择、热力学、实例安装和错误输入。可在仓库根目录单独运行。

```sh
julia --project=. test/m7/runtests.jl
```

## 准备独立参照

使用 Julia 1.12、Python 3.11 和 Cantera 3.2.0。首次运行时准备两个 Julia 项目的依赖。
[生成器](../cantera_reference.py)使用 Cantera 独立积分并计算逐反应进度。CT3 和 CT4 共用六份铂轨迹。
生成器仅输出数值表和输入校验和。Julia 直接解析原始机理。

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=test/platinum -e 'using Pkg; Pkg.instantiate()'
python3 -m venv /tmp/cms-cantera
/tmp/cms-cantera/bin/python -m pip install cantera==3.2.0
export M7_REFERENCE_DIR="$PWD/build/cantera/reference"
/tmp/cms-cantera/bin/python test/cantera_reference.py
```

默认输出目录为 `build/cantera/reference`。可用 `M7_REFERENCE_DIR` 指定其他目录，或用生成器的 `--output` 选项指定一次性输出位置。
生成的表格和报告留在本地。更新任何机理、外部引用或[工况](../../examples/mechanism/interfaces/cases.yaml)后重新生成。

## 离线复跑

已准备依赖的机器可直接复用整个参照目录。设置 `M7_REFERENCE_DIR` 后，以下两个入口都能离线运行，无需安装 Python 或 Cantera。

```sh
export M7_REFERENCE_DIR="$PWD/build/cantera/reference"
export M7_REPORT_DIR="$PWD/build/cantera/report"
julia --project=test/platinum test/platinum/runtests.jl
julia --project=test/platinum test/m7/compare.jl
```

完整运行覆盖 15 个工况的 21 次积分，并检查跨组等价性。可在 `compare.jl` 后追加组名或工况名，例如 `CT7 CT9` 或 `base900`。
运行前按 `SHA256SUMS` 检查机理与工况。检查失败时请核对路径和生成版本。
设置 `M7_REPORT_DIR` 后，`selection.tsv` 记录每相的反应选择、排除、装配及原因，`results.tsv` 记录最大误差、阈值、位置和判定。
检查进程退出码以确认全部断言通过。

## 对照范围和判据

| 组别 | 工况 | 主要检验 |
|---|---|---|
| CT4 | iso900、iso1100、dil900、dil1100、base900、base1100 | 每组分别积分显式位点与指定 PT(S) 后的消元模式。气相压力 101325 Pa，面积密度 100 m⁻¹。base 两组跨过 3000 K 拟合上限，只比较数值 |
| CT5 | ammonia | 720 K 下显式补齐含氨混合气和钌表面初值 |
| CT6 | ozone、renamed | 臭氧摄取、产氧、带电位点守恒及命名与顺序无关性 |
| CT7 | combined、external、split | 单文件、外部段、三文件共用气相。两组粒径与氧化物表面同时反应 |
| CT8 | film、dense | 五种热力学模型、双齿物种、纯表面和解离可逆反应。气相标准压力 1 bar。位点密度分别为 2×10⁻⁵ 和 4×10⁻⁵ mol/m² |
| CT9 | cgs | 与 ozone 对比长度、活化能和单值单位转换。两者均含显式级数、重复行、覆盖率修正、相级和行级 Motz–Wise |

`*.rates.tsv` 每行对应指定状态下的一条来源反应。`initial` 使用工况初值。`positive` 按声明顺序给气相摩尔分数、各实例覆盖率分别分配正比于 1 至物种数的权重，再归一化。CT8 的探测温度在 `thermo.tsv` 中列出。气相反应进度单位为 mol/(m³ s)，表面进度单位为 mol/(m² s)。表面正逆系数乘以 1000 的 1 减相应级数次方，平衡常数乘以 1000 的净计量数次方，统一到 mol、m、s 基准。`-` 表示该项不作对照。不可逆行必须严格关闭逆向。净进度误差按正逆进度绝对值中的较大者归一化。代数相对误差限为 10⁻¹²，极小进度的绝对误差限为相应单位下的 10⁻¹⁰⁰。热容、熵单位为 J/(mol K)，焓、自由能单位为 J/mol。

`*.csv` 的时间单位为 s，温度为 K，气体浓度为 mol/m³。`实例:物种` 列为覆盖率。CT4 按 CT3 的时间网格积分至 1 s，等温 302 点，绝热 2568 点。其他工况从 0 到 10 s 共 262 点。Julia 仅从参照中取出采样时间，初值和边界条件来自 [cases.yaml](../cases.yaml)。两端分别使用 Cantera ReactorNet 和 Julia CVODE_BDF，绝对容差分别为 10⁻²³ 和 10⁻²²。相对容差均为 10⁻¹¹，只有 Julia 的 CT8 取 10⁻¹³，以便核对 10 s 时的平衡残差。Sundials 忽略 `isoutofdomain`，因此另查采样状态的守恒及温度。能量漂移仅按气相内能变化除以初始气相体积定容热容与初温之积。

CT4 沿用 CT3 的四项绝对误差上限。其他工况的气相浓度按各物种初值取 10⁻⁶ 相对误差，零初值预设 10⁻¹⁰ mol/m³ 绝对误差。浓度列报告绝对误差最大的物种和该物种的限值，代码对每个物种分别检查。覆盖率按容量归一后取 10⁻⁶ 绝对误差，温度按初温取 10⁻⁶ 相对误差。元素、电荷和能量相对误差限为 10⁻⁸。显式与消元模式的位点残差限分别为 10⁻⁸ 和 2×10⁻¹⁵。

CT8 另用化学势相等独立构造平衡态。由氢气分压和各物种的标准自由能计算 θZ/θU 与 θD/θU²，再由 θU + θZ + θD = 1 求得各覆盖率。解析平衡态及独立积分到 10 s 的末态均要求三条可逆反应各自的正逆进度严格为正，净进度绝对值与较大单向进度的比值不超过 10⁻¹²。
