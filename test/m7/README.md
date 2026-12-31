# M7 标准 Cantera 气相与表面机理验收

用同一个 `load_mechanism` 入口读取原始 Cantera 文件。得到的 `Mechanism` 保存气相、表面定义和来源。反应器只安装调用者列出的实例。每个实例有独立的几何、库存和覆盖率，所有实例与气相一起积分。

```julia
using ChemMechSim
m = load_mechanism("test/m7/data/ptcombust.yaml")
r = BatchReactor(m; surfaces=[(phase="Pt_surf", area_per_volume=100.0)],
                 energy=:adiabatic)
sol = simulate(r, (0., 1.); temperature=900., pressure=101325.)
```

[单文件示例](../../examples/interfaces/cantera_batch.jl)输出终温与覆盖率。[多文件示例](../../examples/interfaces/cantera_particles.jl)安装两个碳颗粒群和一个氧化物表面。[接口说明](../../docs/src/interfaces.md)给出初值优先级、几何和错误处理。[格式说明](../../docs/src/mechanism_format.md)列出热力学和速率模型。

## 离线复跑

在 ChemMechSim.jl 根目录执行。沿用主项目与原有铂对照项目。首次使用需要准备好两个项目的 Julia 依赖。以下四条命令不调用 Python 或 Cantera。

```sh
julia --project=. examples/interfaces/cantera_batch.jl
julia --project=. examples/interfaces/cantera_particles.jl
julia --project=. test/m7/runtests.jl
out=$(mktemp -d)
M7_REPORT_DIR="$out" julia --project=test/platinum test/m7/compare.jl
ls "$out"
```

也可以把 `out` 设为指定的输出目录。验收以进程成功退出和每项判据通过为准。完整运行会额外比较等价输入的初值、右端项和轨迹。只运行单组时，命令末尾加上组名，如 `CT8`。测试按 [SHA-256 清单](reference/SHA256SUMS)验证原始文件、外部引用和[工况](cases.yaml)。独立参照的[生成方法、时间网格和容差](reference/README.md)与[脚本](reference.py)一并提供。脚本只输出数值表和校验和。

## 环境与结果

2026-12-30 在 Julia 1.12.7、ChemMechSim 1.5.0 的本地开发版本上运行。核心库以 `ff4b44d` 为基线，宿主以 `dc45f4f` 为基线。对照环境使用 ModelingToolkit 11.26.8、OrdinaryDiffEq 6.111.0、SciMLBase 2.155.2、Sundials.jl 6.3.0、Sundials 7.5.0 和 YAML.jl 0.4.17。参照使用 Python 3.11.14、Cantera 3.2.0、NumPy 2.4.6 和 ruamel.yaml 0.19.1。铂、GRI 和钌输入与该 Cantera 发行包逐字节相同。

库内 226 项检查全部通过。离线对照 6716 项检查全部通过，包含 15 个工况的 21 次联合积分。详见[逐项误差及位置](report/results.tsv)、[各相选择和装配行数](report/selection.tsv)及[开发记录](decisions.tsv)。两个入口单独计数，均不加入 M5 历史统计。

| 验收 | 实测结果 |
|---|---|
| C14 | 11 项通过。先验证相 ID 和邻接，再检查物理支持。选定独立气相时无需加载未选体相 |
| C15 | 18 项通过。重复安装共享气相，未改实例的局部通量和库存保持不变，气相收支为各实例贡献之和 |
| C16 | 33 项通过。无位点转移守恒，球面与等效面积一致，翻倍面积只改变面速率对应的体积进度 |
| CT4 | 气相 32 个物种、186 行，由 declared-species 排除 GRI 的另 139 行。铂表面 11 个物种、24 行，含 3 行自动可逆。六工况分别运行显式和空位消元模式至 1 s。核对 300 K 和 900 K 的初温提示 |
| CT5 | 钌机理气相 4 个物种、0 行，表面 6 个物种、12 行，位点密度 2.6079×10⁻⁵ mol/m²。缺项诊断通过，补齐后积分至 10 s，N(s) 覆盖率峰值超过 0.9 |
| CT6 | 臭氧末浓度低于初值的 10%，气相氧气增加，吸附臭氧的覆盖率峰值超过 0.8。元素、电荷和位点均守恒。重命名和重排物种后轨迹一致 |
| CT7 | 单文件、外部引用和三文件组合给出相同初值、导数和轨迹。两组碳颗粒与氧化物共用一份气相，分别装配 4、4、3 行 |
| CT8 | 7 个物种在 11 个温度下逐一比较 4 个热力学量。两种位点密度、等温和绝热轨迹均通过。另核对解析平衡态和 10 s 末态 |
| CT9 | 等价单位、显式级数、覆盖率修正、黏附和重复行通过。另检查原始概率边界、校正值大于 1、零覆盖度、负级数和非反应物级数。错误输入见[解析测试](boundaries.jl)及[装配测试](reactor.jl) |

### 误差和守恒

[402 项指标](report/results.tsv)均通过。气相逐行进度的单位为 mol/(m³ s)，表面为 mol/(m² s)。下表给出相对误差的最大值。净进度的分母取参照正、逆进度绝对值中的较大者。极小进度另设同单位的绝对判据，详见[容差表](cases.yaml)。不可逆行单独检验逆向系数和进度严格为零。

| 基准 | 正向 | 逆向 | 净进度 | 限值 |
|---|---:|---:|---:|---:|
| 气相体积 | 9.49e-15 | 2.23e-14 | 1.80e-14 | 1e-12 |
| 表面面积 | 1.96e-14 | 2.32e-14 | 1.96e-14 | 1e-12 |

按工况分别应用限值后，整组对照的最大绝对偏差均出现在显式位点的 base900 工况。下表的限值专用于 CT4 绝热轨迹。等温、其他材料和零初值物种另用各自的判据。

| 轨迹 | 最大绝对偏差 | 位置 | 限值 |
|---|---:|---|---:|
| 气相浓度 (mol/m³) | 6.84e-8 | O₂，0.02023745 s | 2e-5 |
| 覆盖率 | 3.49e-9 | PT(S)，1 s | 2e-6 |
| 温度 (K) | 5.03e-5 | 0.0202373 s | 0.01 |
| 终温 (K) | 2.15e-7 | 1 s | 1e-5 |

最大气相内能相对漂移为 2.95e-9，显式位点最大偏差为 3.58e-9。两者限值均为 1e-8。CT8 的最大平衡残差为 6.64e-15，限值为 1e-12。初次复跑中，10 s 末态的残差曾达到 4.14e-12。仅将 Julia 端 CT8 的积分相对容差从 1e-11 收紧至 1e-13，保留验收限值。复跑时浮点运算顺序会影响峰值和出现时刻。

独立参照还在空目录重新生成过一次。15 个轨迹文件、15 个逐行进度文件、热力学表与输入校验和清单均逐字节一致。

## 原有验收的复跑方法

运行前将 `HOST` 设为 kpp-cantera-converter_geoschem 仓库绝对路径。以下在核心库根目录开始。M5 的完整入口包含 `Pkg.test()` 和 M1 至 M4，不需要另加一次全包计数。M6 保留已有铂参照流程。M7 的离线对照不读取 M6 的导出物。

```sh
CMS="$PWD"
export OPENBLAS_NUM_THREADS=1
PYTHON="$HOST/build/pr-kpp/venv/bin/python" julia --project=test/platinum test/platinum/runtests.jl
cd "$HOST"
OUT="$HOST/julia_runner/output/interfaces/m7/$(date -u +%Y%m%dT%H%M%SZ)"
python3 tools/run_interface_regression.py run --cms "$CMS" --output "$OUT" --jobs 12
python3 tools/run_interface_regression.py report "$OUT"
```

原有 `Pkg.test()` 通过 5160 项。完整 M5 的 [25 个任务](report/m5.tsv)均通过，离线重建报告也通过。宿主内的完整报告位于 `julia_runner/output/interfaces/m7/20261230T142906Z/report.md`。该次记录的 107 个核心库输入与 120 个宿主输入均已核对 SHA-256。

初次运行发现旧式负产物系数的分隔符回归，修复后重新执行了全部任务。M1、M2 覆盖原有气相、壁面、气溶胶和 R784。M3 的 fullchem 14.8.0 在两个变体下分别对比 363 个物种，记录 123 个通道的积分，时间跨度为 60 s、1 h、1 天和 4 天。4 天时，bath 与 native 变体的最大误差占各自限值的比例分别为 1.58e-7 和 3.02e-8。M4 的八个烟炱工况及独立参照复核通过。宿主各任务的断言数有重叠。

M6 的 C11 至 C13 及纯表面重排共 161 项，已计入原有的 722 项界面测试。独立铂对照 CT3 另有 88 项通过。[六工况结果](report/ct3.tsv)列出浓度、覆盖率、温度、终温误差和守恒量。等温工况的能量漂移不适用。

## 范围和限制

- 当前模型使用单一理想气相和多个独立理想表面。暂不求解体相、非理想表面、跨表面直接反应、独立固体温度或表面热惯性。气相内能决定绝热温度。联合模型使用求解器的数值或自动微分方法，不提供分片解析雅可比或参数 VJP。
- 两个 base 工况终温约为 3106 K 和 3167 K，超过部分 NASA7 拟合温区。这两项仅表明数值实现一致。合成臭氧机理只用于验证动力学和守恒。
- CVODE_BDF 提示忽略 `isoutofdomain`。对照脚本另行检查输出网格上的正温度、能量和守恒，无法据此判断每一个内部试探步。默认铂示例使用 Rodas5P，求解器会重选过小的初始步长。
- 宿主 fullchem 14.5.0 未做四天轨迹验证。Hg 沿用关闭光解的 30 分钟箱式验证。M4 的烟炱半衰期与文献观测仍有差异。本次未做性能验收。
