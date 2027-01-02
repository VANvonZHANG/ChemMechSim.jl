# ChemMechSim.jl

**[English](README.md)** | 简体中文

[![CI](https://github.com/VANvonZHANG/ChemMechSim.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/VANvonZHANG/ChemMechSim.jl/actions/workflows/CI.yml)
[![Docs](https://github.com/VANvonZHANG/ChemMechSim.jl/actions/workflows/Documenter.yml/badge.svg)](https://vanvonzhang.github.io/ChemMechSim.jl/)
[![Julia](https://img.shields.io/badge/Julia-1.12%2B-9558B2.svg)](https://julialang.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-informational.svg)](LICENSE)

> 中文版由英文版（`README.md`）派生；英文版为权威版本，中文版可能滞后。

ChemMechSim 用 Julia 和 ModelingToolkit 模拟气相、表面及体相反应。

> **状态：** 可用。机理解析（Cantera-YAML 子集）、逐反应 lowering 到带单位的 ModelingToolkit `ODESystem`、反应分片解析 Jacobian 与 SciML 求解链路已实现并经 Cantera 对照验证；详细 API 见 `examples/demos/brusselator.jl`。

使用 `load_mechanism` 直接读取原始 Cantera 气相和表面 YAML，再用 `BatchReactor` 安装各个壁面或颗粒群。可运行[铂燃烧示例](examples/interfaces/cantera_batch.jl)和[多文件颗粒示例](examples/interfaces/cantera_particles.jl)，或查看[独立数值对照的复跑方法](test/m7/README.md)。

求解器用 mol 保存全部动态物种。定容气相初值仍用 mol/m³，定压 `n_A` 仍用 mol。
涉及原始解、回调、检查点或灵敏度的代码见[迁移说明](docs/src/mol_state.md)和[2 L 示例](examples/demos/mol_state.jl)。

[体相指南](docs/src/bulk.md)介绍纯液相和多个实例的用法。可运行[无气相液体反应](examples/demos/liquid_batch.jl)、[可逆动力学](examples/demos/bulk_kinetics.jl)和[溶剂、变体积与压力](examples/demos/bulk_volume.jl)示例。

## 快速开始

```julia
using Pkg; Pkg.add(["ChemMechSim", "OrdinaryDiffEq"])  # OrdinaryDiffEq 提供 FBDF
using ChemMechSim, OrdinaryDiffEq

# GRI-Mech 3.0 随包分发（位于包目录内）：
mech  = load_mechanism(joinpath(pkgdir(ChemMechSim), "examples", "mechanism", "gri30.yaml"))  # Cantera-YAML → Mechanism
rx    = BatchReactor(mech; mode=:adiabatic_constV)               # 便捷模式 → MTK ODESystem
u0 = initial_state(rx; temperature=1500.0, pressure=101325.0,
                   X=Dict("CH4"=>1, "O2"=>2, "N2"=>7.52))
sol   = simulate(rx, (0.0, 5.0e-3); u0=u0, solver=FBDF())        # → ODESolution
```

## 范围（当前框架）

- 数据层（纯 Julia）：`SpeciesData`、`ReactionData`、`Mechanism`、`AbstractKinetics` 层级（基元/第三体/Lindemann/Troe/PLOG + 热力学逆速率）
- 单位系统：`ChemUnits`（DynamicQuantities，SI/mol），构建期量纲检查
- 分层接口：`simulate`（一键）/ `build_problem`（SciML `ODEProblem`）/ `extract_system`（可检查的 `ODESystem`）/ `lower_to_mtk`（裸 MTK 中间结果原语）
- 速率律扩展协议：`struct + body + paramspec + needs_T`，公式只写一遍，数值与符号调用同源
- 反应器模式：`:kinetic` / `:fixedT` / `:adiabatic_constV` / `:adiabatic_constP`

## Performance

`examples/perf/bench_pipeline_stages.jl`（3 次中位数，Julia 1.12.7；恒容绝热 CH₄-air 点火，FBDF @ reltol=1e-8/abstol=1e-12，反应分片 Jacobian，KLU）：

| 机理 | build | JIT 编译 | 冷求解 | 热求解 |
|---|---:|---:|---:|---:|
| GRI-Mech 3.0（53 sp / 325 rxn） | 2.5 s | 9.9 s | 10.2 s | 0.27 s |
| FFCM 2.0（96 sp / 1054 rxn） | 8.4 s | 31.2 s | 31.7 s | 0.55 s |
| Aramco 3.0（581 sp / 3037 rxn） | 47.5 s | 197.9 s | 201.5 s | **3.55 s** |

- **最大机理的热求解快于 Cantera**（同容差 `IdealGasReactor` 3.87 s），积分步数约为其一半（898 对 1783）。
- 冷求解由生成代码的一次性 LLVM JIT 编译主导；热求解复用已编译函数。
- 线性求解器对比（KLU/UMFPACK/Sparspak/Pardiso/MUMPS）见 `examples/perf/bench_linsolver_matrix.jl`。

## 文档

- [PLOG 与烟炱测试说明](docs/src/validation.md#plog-and-soot-test-references)介绍如何在测试时生成参照表，以及如何离线复用。
- 用户文档：<https://vanvonzhang.github.io/ChemMechSim.jl>（Getting started 与完整 API reference，英文）
- [`examples/README.md`](examples/README.md)——导览：demo 学习路径、Cantera 对照验证工作流、性能基准

## 相关包

[ReactionMechanismSimulator.jl](https://github.com/ReactionMechanismGenerator/ReactionMechanismSimulator.jl)（RMS）是已注册、活跃维护的 Julia 包，同样从 Cantera YAML 读取并模拟大型气相机理——若它已满足你的工作流，请继续使用。ChemMechSim.jl 的差异在于架构取向：我们要求机理本身成为 ModelingToolkit/Catalyst 的 `ODESystem` 主产物——可检视、可符号变换、可与 SciML 生态组合；这一表征是架构级的，因此我们选择新写一个包而非改造既有包。在此之上，ChemMechSim.jl 提供：

- 带构建期量纲检查的单位感知数据层（DynamicQuantities）；
- 可扩展速率律协议（`rate_type_handlers`），无需 fork 即可接入自定义速率类型；
- 显式反应器物理预设（`:kinetic` / `:fixedT` / `:adiabatic_constV` / `:adiabatic_constP`），带守恒不变量（U、H）；
- 面向刚性大机理的可选 Jacobian 策略（验证至 Aramco 3.0，581 物种）。

v1.0.0 面向气相化学；多相、多状态反应器模型为规划中的扩展。

## 第三方数据

`examples/mechanism/` 以**未修改、附署名**的方式随包再分发第三方反应机理，供验证与示例使用。本仓库的 MIT 许可仅覆盖其原创代码与文档——下表机理文件不在该授权范围内，受各自来源约束。其余 fixture（如 `brusselator.yaml`）为本仓库自创的 toy 机理。

| 文件 | 来源 | 署名 |
|---|---|---|
| `gri30.yaml` | GRI-Mech 3.0，经 Cantera `ck2yaml` 转换引入（Cantera 为 BSD-3-Clause） | 按 [GRI-Mech 官网](http://combustion.berkeley.edu/gri-mech/version30/text30.html)要求引用：*Gregory P. Smith, David M. Golden, Michael Frenklach, Nigel W. Moriarty, Boris Eiteneer, Mikhail Goldenberg, C. Thomas Bowman, Ronald K. Hanson, Soonho Song, William C. Gardiner, Jr., Vitali V. Lissianski, and Zhiwei Qin*, http://www.me.berkeley.edu/gri_mech/ |
| `ptcombust.yaml`、`example_data/ammonia-Ru-Ba-YSZ-CSM-2019.yaml` | Cantera 3.2.0 | [Cantera 许可证](examples/mechanism/Cantera-License.txt)。原始文献见文件头中的 Deutschmann 等（1996）及 Zhang 等（2019）。 |
| `h2o2.yaml`、`test/data/h2o2.yaml` | Cantera `data/h2o2.yaml`（GRI-Mech 3.0 的 H2-O2 子机理） | BSD-3-Clause（Cantera）；未修改分发 |
| `FFCM2.yaml` | [FFCM-2](https://web.stanford.edu/group/haiwanglab/FFCM2/) 2023 年 7 月版，© Stanford Foundational Fuel Chemistry Model Initiative | 要求引用：*Y. Zhang, W. Dong, L. Vandewalle, R. Xu, G.P. Smith and H. Wang, "Foundational Fuel Chemistry Model Version 2.0 (FFCM-2)", https://web.stanford.edu/group/haiwanglab/FFCM2, 2023*（亦嵌于文件头） |
| `AramcoMech3.0.{MECH,THERM,TRAN}`（含我们转换的 `AramcoMech3.0.yaml`） | [戈尔韦大学燃烧化学中心](https://c3.universityofgalway.ie/combustionchemistrycentre/mechanismdownloads/)，AramcoMech 3.0（2018） | 官方下载页未提供这些文件的许可条款；此处以未修改、附署名方式再分发。引用来源论文：*C-W. Zhou, Y. Li, U. Burke, C. Banyon, K.P. Somers, S. Khan, J.W. Hargis, T. Sikes, E.L. Petersen, M. AlAbbad, A. Farooq, Y. Pan, Y. Zhang, Z. Huang, J. Lopez, Z. Loparo, S.S. Vasu, H.J. Curran, "An experimental and chemical kinetic modeling study of 1,3-butadiene combustion: Ignition delay time and laminar flame speed measurements", Combustion and Flame 197 (2018) 423-438*（[doi](https://doi.org/10.1016/j.combustflame.2018.08.006)） |
