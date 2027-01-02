# ChemMechSim.jl

**English** | [简体中文](README.zh-CN.md)

[![CI](https://github.com/VANvonZHANG/ChemMechSim.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/VANvonZHANG/ChemMechSim.jl/actions/workflows/CI.yml)
[![Docs](https://github.com/VANvonZHANG/ChemMechSim.jl/actions/workflows/Documenter.yml/badge.svg)](https://vanvonzhang.github.io/ChemMechSim.jl/)
[![Julia](https://img.shields.io/badge/Julia-1.12%2B-9558B2.svg)](https://julialang.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-informational.svg)](LICENSE)

ChemMechSim models gas chemistry, reactive surfaces, and bulk reactions in Julia.

> **Status:** Usable. Cantera-YAML (subset) mechanism parsing, per-reaction lowering to
> unit-carrying ModelingToolkit `ODESystem`s, reaction-sharded analytic Jacobians, and the
> SciML solve chain are implemented and validated against Cantera. For a first tour of the
> API see `examples/demos/brusselator.jl`.

Read a shared ideal gas and its surfaces with `load_mechanism`, then install
each wall or particle population on a `BatchReactor`. See the [Cantera YAML
guide](docs/src/interfaces.md), [platinum example](examples/interfaces/cantera_batch.jl)
and [multi-file example](examples/interfaces/cantera_particles.jl).

Dynamic species now use **mol** in solver vectors. Fixed-volume gas input
still uses mol/m³. See the [migration guide](docs/src/mol_state.md) and
[2 L callback example](examples/demos/mol_state.jl) before reusing raw states.

The [bulk phase guide](docs/src/bulk.md) covers pure liquids and multiple
instances. Run the [liquid example](examples/demos/liquid_batch.jl),
[reversible reaction](examples/demos/bulk_kinetics.jl) or
[solvent and volume example](examples/demos/bulk_volume.jl).

## Quick start

```julia
using Pkg; Pkg.add(["ChemMechSim", "OrdinaryDiffEq"])  # OrdinaryDiffEq provides FBDF
using ChemMechSim, OrdinaryDiffEq

# GRI-Mech 3.0 ships inside the package tarball:
mech    = load_mechanism(joinpath(pkgdir(ChemMechSim), "examples", "mechanism", "gri30.yaml"))  # Cantera-YAML → Mechanism
reactor = BatchReactor(mech; mode=:adiabatic_constV)        # convenience preset → MTK ODESystem

# Stoichiometric CH4-air at 1500 K, 1 atm (same setup as examples/validation/gri30_ignition.jl)
u0 = initial_state(reactor; temperature=1500.0, pressure=101325.0,
                   X=Dict("CH4"=>1, "O2"=>2, "N2"=>7.52))

sol = simulate(reactor, (0.0, 5e-3); u0 = u0, solver = FBDF(), reltol = 1e-8, abstol = 1e-12)
```

## Features

- **Data layer** (pure Julia): `SpeciesData`, `ReactionData`, `Mechanism`, and the
  `AbstractKinetics` hierarchy (elementary / third-body / Lindemann / Troe / PLOG +
  thermodynamic reverse rates)
- **Unit system**: `ChemUnits` (DynamicQuantities, SI/mol) with build-time dimensional checks
- **Layered interface**: `simulate` (one call) → `build_problem` (SciML `ODEProblem`) →
  `extract_system` (inspectable `ODESystem`) → `lower_to_mtk` (bare MTK primitives)
- **Rate-law extension protocol**: `struct + body + paramspec + needs_T` — write the formula
  once; the numeric and symbolic paths share it
- **Reactor modes**: `:kinetic` / `:fixedT` / `:adiabatic_constV` / `:adiabatic_constP`

## Related packages

[ReactionMechanismSimulator.jl](https://github.com/ReactionMechanismGenerator/ReactionMechanismSimulator.jl) (RMS) is a registered, actively maintained Julia package that also simulates large gas-phase mechanisms read from Cantera YAML — if it already fits your workflow, keep using it. ChemMechSim.jl exists because we wanted the mechanism itself to be a ModelingToolkit/Catalyst `ODESystem` as the primary artifact — inspectable, symbolically transformable equations that compose with the wider SciML ecosystem — and that representation is architectural, so we built a new package rather than rearchitecting an existing one. On that foundation ChemMechSim.jl offers:

- a unit-aware data layer (DynamicQuantities) with dimension checks at construction time;
- an extensible rate-law protocol (`rate_type_handlers`) — custom rate types without forking the package;
- explicit reactor-physics presets (`:kinetic` / `:fixedT` / `:adiabatic_constV` / `:adiabatic_constP`) with conserved invariants (U, H);
- selectable Jacobian strategies for stiff, large mechanisms (validated to Aramco 3.0, 581 species).

v1.0.0 targets gas-phase chemistry; multiphase and multi-state reactor models are planned extensions.

## Performance

`examples/perf/bench_pipeline_stages.jl` (median of 3; Julia 1.12.7; const-V adiabatic
CH4-air ignition, FBDF @ reltol=1e-8/abstol=1e-12, reaction-sharded analytic Jacobian, KLU):

| Mechanism | build | JIT compile | cold solve | warm solve |
|---|---:|---:|---:|---:|
| GRI-Mech 3.0 (53 sp / 325 rxn) | 2.5 s | 9.9 s | 10.2 s | 0.27 s |
| FFCM 2.0 (96 sp / 1054 rxn) | 8.4 s | 31.2 s | 31.7 s | 0.55 s |
| Aramco 3.0 (581 sp / 3037 rxn) | 47.5 s | 197.9 s | 201.5 s | **3.55 s** |

- On the largest mechanism the **warm solve is faster than Cantera** (same tolerance:
  `IdealGasReactor` 3.87 s), with roughly half the integration steps (898 vs 1783).
- Cold solves are dominated by the one-time LLVM JIT compilation of generated code; warm
  solves reuse the compiled functions.
- Linear-solver comparison (KLU / UMFPACK / Sparspak / Pardiso / MUMPS):
  `examples/perf/bench_linsolver_matrix.jl`.

## Adjoint gradients

Reverse-mode (adjoint) gradients of ODE-solution objectives work on both `build_problem`
paths, with the pieces above: the sharded `jac!` accepts the dense buffer the reverse
pass hands it, `flat_params`/`flat_to_mtk` are the parameter channel, and `state_index`
protects objectives from MTK's state ordering. SciMLSensitivity/Zygote are **not**
dependencies of the package — load them yourself and use the recipe below (exactly what
`test/test_adjoint_sensitivity.jl` runs in CI):

```julia
using OrdinaryDiffEq, LinearSolve, ADTypes, SciMLSensitivity, Zygote

prob = build_problem(reactor, u0, (0.0, tf); jac = true)   # or jac=false for the MTK path
v0   = ChemMechSim.flat_params(prob)                       # Vector, parameters(sys) order
sys  = extract_system(reactor)
iA   = ChemMechSim.state_index(sys, "A")
Vgas = state_layout(sys).volume

G(v) = (sol = solve(remake(prob, p = ChemMechSim.flat_to_mtk(prob, v)),
                    FBDF(autodiff = ADTypes.AutoFiniteDiff(), linsolve = LUFactorization());
                    reltol = 1e-10, abstol = 1e-12, saveat = [tf],
                    sensealg = InterpolatingAdjoint());
        sol.u[end][iA])

grad = Zygote.gradient(G, v0)[1] ./ Vgas  # fixed-volume concentration gradient
```

Two runnable applications of the same channel:

- **Parameter fitting** — [`examples/demos/fit_parameters.jl`](examples/demos/fit_parameters.jl):
  minimize a relative-residual misfit over θ = log k with Optimization.jl's Adam; each
  iteration costs one forward + one adjoint solve, independent of parameter count.
  Optimization.jl v5 notes baked into the demo: the objective must take `f(θ, p)`,
  pass `p = nothing` to `OptimizationProblem`, and the callback receives an
  `OptimizationState` (`.iter`/`.objective`/`.u`).
- **Sensitivity ranking** — [`examples/atmospheric/mcm_sensitivity.jl`](examples/atmospheric/mcm_sensitivity.jl):
  one reverse pass through the 1843-species MCM box model (frozen photolysis — no
  runtime callbacks) yields ∂O₃/∂(all ~5600 thermal rate constants) simultaneously;
  the demo cross-checks against finite differences, ranks reactions by the
  dimensionless elasticity |∂ln O₃/∂ln k|, and propagates a first-order uncertainty.
  On mechanisms of this size force the tape-based VJP — `sensealg =
  InterpolatingAdjoint(autojacvec = ReverseDiffVJP(false))` with `using ReverseDiff` —
  and budget the first gradient as a heavyweight one-time compile.

For isothermal mechanisms `build_problem(...; jac=true, param_vjp=true)` attaches a
generated `vjp_p` so the adjoint parameter gradient skips SciMLSensitivity's AD tape
entirely — assembled from Sᵀλ and per-reaction local ForwardDiff (GRI30 first gradient:
see CHANGELOG for the measured speedup). Temperature-parameter sensitivity still uses
the default channel.

Standing caveats: kinks (clamps, cutoffs) make gradients meaningless at the kink;
discrete callbacks (e.g. the atmospheric diurnal ticks) need segmented treatment; and
λ grows exponentially on chaotic trajectories — adjoint gradients there are correct but
numerically delicate. `remake(prob, p = v::Vector)` is broken on this ModelingToolkit
version (`FieldError: initials`) — always wrap with `flat_to_mtk`.

## Documentation

- [PLOG and soot test setup](docs/src/validation.md#plog-and-soot-test-references) covers Python dependencies and offline replay.
- [`examples/README.md`](examples/README.md) — guided tour: demo learning path, validation
  workflows vs Cantera, performance benchmarks
- User documentation: <https://vanvonzhang.github.io/ChemMechSim.jl> — getting started
  and the full API reference

## Third-party data

`examples/mechanism/` redistributes third-party reaction mechanisms **unmodified and with
attribution, for validation and example use**. The MIT license of this repository covers
its original code and documentation only — the mechanism files below are excluded from
that grant and remain subject to their respective sources. All other fixtures
(e.g. `brusselator.yaml`) are original toy mechanisms of this repository.

| Files | Source | Attribution |
|---|---|---|
| `gri30.yaml` | GRI-Mech 3.0, vendored via Cantera's `ck2yaml` conversion (Cantera is BSD-3-Clause) | Cite as the [GRI-Mech site](http://combustion.berkeley.edu/gri-mech/version30/text30.html) requests: *Gregory P. Smith, David M. Golden, Michael Frenklach, Nigel W. Moriarty, Boris Eiteneer, Mikhail Goldenberg, C. Thomas Bowman, Ronald K. Hanson, Soonho Song, William C. Gardiner, Jr., Vitali V. Lissianski, and Zhiwei Qin*, http://www.me.berkeley.edu/gri_mech/ |
| `ptcombust.yaml`, `example_data/ammonia-Ru-Ba-YSZ-CSM-2019.yaml` | Cantera 3.2.0 | [Cantera license](examples/mechanism/Cantera-License.txt). See Deutschmann et al. (1996) and Zhang et al. (2019) in the file headers. |
| `h2o2.yaml`, `test/data/h2o2.yaml` | Cantera `data/h2o2.yaml` (H2-O2 submechanism of GRI-Mech 3.0) | BSD-3-Clause (Cantera); distributed unchanged |
| `FFCM2.yaml` | [FFCM-2](https://web.stanford.edu/group/haiwanglab/FFCM2/), July 2023 release, © Stanford Foundational Fuel Chemistry Model Initiative | Citation required: *Y. Zhang, W. Dong, L. Vandewalle, R. Xu, G.P. Smith and H. Wang, "Foundational Fuel Chemistry Model Version 2.0 (FFCM-2)", https://web.stanford.edu/group/haiwanglab/FFCM2, 2023* (also embedded in the file header) |
| `AramcoMech3.0.{MECH,THERM,TRAN}` (+ `AramcoMech3.0.yaml`, our `ck2yaml` conversion) | [Combustion Chemistry Centre, University of Galway](https://c3.universityofgalway.ie/combustionchemistrycentre/mechanismdownloads/), AramcoMech 3.0 (2018) | The download site provides no license for these files; they are redistributed here unmodified with attribution. Cite the source publication: *C-W. Zhou, Y. Li, U. Burke, C. Banyon, K.P. Somers, S. Khan, J.W. Hargis, T. Sikes, E.L. Petersen, M. AlAbbad, A. Farooq, Y. Pan, Y. Zhang, Z. Huang, J. Lopez, Z. Loparo, S.S. Vasu, H.J. Curran, "An experimental and chemical kinetic modeling study of 1,3-butadiene combustion: Ignition delay time and laminar flame speed measurements", Combustion and Flame 197 (2018) 423-438* ([doi](https://doi.org/10.1016/j.combustflame.2018.08.006)) |

## License

[MIT](LICENSE)
