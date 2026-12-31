# ChemMechSim.jl examples

Examples run in their own environment (plotting / linear-solver / benchmark
dependencies are **not** package dependencies). One-time setup from the repo root:

    julia --project=examples -e 'using Pkg; Pkg.develop(path=".."); Pkg.instantiate()'

Then run any example with:

    julia --project=examples examples/<dir>/<script>.jl

## Layout

| Dir | Purpose |
|---|---|
| [`demos/`](demos/) | Small toy-mechanism demos, one per framework feature. The recommended learning path (Phase 1 → extensibility). |
| [`interfaces/`](interfaces/) | Reversible wall uptake, two aerosol sizes and [ozone oxidation of benzo[a]pyrene on soot](interfaces/soot_ozone.jl). These run with the root project. |
| [`validation/`](validation/) | Real-mechanism accuracy validation vs Cantera — Julia ignition scripts + the Python reference/figure workflow. |
| [`perf/`](perf/) | Performance benchmarks and large-mechanism coverage probes. |
| [`mechanism/`](mechanism/) | Mechanism fixtures (GRI30, H2-O2, FFCM2, Aramco 3.0). |
| [`atmospheric/`](atmospheric/) | Atmospheric box model — MCM alkanes/alkenes (1843 species), `:kinetic` mode, direct source load via example-side rate types; frozen + diurnal 8-day runs. **Read its README's limits section before drawing conclusions.** |

## demos/ — learning path

Each demo builds a tiny mechanism inline (no YAML) and exercises one layer of the
framework. Read in this order; each assumes the one before it.

| Script | Phase | Demonstrates |
|---|---|---|
| `brusselator.jl` | 1 | Three input routes (programmatic / Catalyst import / YAML) -> one `Mechanism`; limit-cycle solve + CairoMakie phase portrait |
| `batch_reactor.jl` | 2 | `BatchReactor` script API + convenience modes |
| `h2o2_subset.jl` | 2.5b | H2-O2 subset, unit-aware lowering, elementary + third-body + Troe |
| `fixedT_reactor.jl` | 3 | Isothermal reactor, thermodynamic reverse rate, EOS pressure output |
| `adiabatic_reactor.jl` | 4a | Const-V adiabatic, internal-energy conservation, T-as-state |
| `adiabatic_constP_reactor.jl` | 4b | Const-P adiabatic (path A, pure ODE), enthalpy conservation |
| `custom_ratelaw.jl` | ext. | User-defined rate law lowered with zero framework edits (L2 generic materializer) |

## validation/ — ChemMechSim vs Cantera

Two complementary workflows; both need `pip install cantera` (Cantera is **not** a CI
dependency — only the generated CSVs are committed/used).

**A. Per-mechanism ignition (interactive, single mechanism, CairoMakie plot):**

    cd examples/validation && python3 <mech>_ref.py && cd ../..   # generate the Cantera ref CSV
    julia --project=examples examples/validation/<mech>_ignition.jl       # ChemMechSim solve + comparison plot

Scripts: `h2o2_ignition.jl` (P5a, const-V + const-P), `gri30_ignition.jl` (P5b),
`ffcm2_ignition.jl`, `aramco_ignition.jl`. Metric: ignition-delay relative diff at
max |dT/dt|.

**B. Combined-species validation (publication figures + error table):**

    python3 examples/validation/gen_ref_species.py                 # Cantera T + 5 species for all 3 mechs
    julia --project=examples examples/validation/export_species.jl        # ChemMechSim side (jac=true + UMFPACK)
    python3 examples/validation/plot_validation.py                 # 3 single-mech figures + 1 combined + validation_errors.txt

See [`validation/README.md`](validation/README.md) for details.

> **PLOG rate validation** lives in the test suite, not here: `test/test_plog.jl`
> ("Phase 6 T5") compares `plog_rate` against Cantera kf committed in
> `test/data/plog_ref_rates.csv`, regenerable via `test/tools/plog_ref.py`.

## perf/

| Script | Measures |
|---|---|
| `bench_pipeline_stages.jl` | Pipeline-stage decomposition benchmark — parse / lowering / build_problem / cold / warm (JIT = cold − warm) per mechanism (GRI30/FFCM2/Aramco) on the reaction-sharded Jacobian path, with an untimed h2o2 warmup; writes `output/bench_pipeline.csv` |
| `bench_linsolver_matrix.jl` + `plot_bench.py` | mechanism × linear-solver benchmark matrix on the `jac=true` path (GRI30/FFCM2/Aramco × 5 linear solvers): end-to-end solve time + a standalone linear-solve micro-benchmark + trajectory accuracy vs a reference. Streams CSVs → publication figures. Run on the target machine: `julia --project=examples examples/perf/bench_linsolver_matrix.jl --repeats 5`, then `python3 examples/perf/plot_bench.py`. |
| `jacobian_sparsity_figure.jl` | Fig. 7 Jacobian nonzero-pattern workflow. Supports all three data paths: `--sources sharded` for the reaction-sharded sparse template used for the publication figure; `--sources mtk` for `ModelingToolkit.calculate_jacobian(sys; sparse=true)` cross-checks on small/medium mechanisms; `--sources bench` to import `bench_matrix.csv` summary statistics when only `nnz`/density, not row-col coordinates, are needed. |

> `aramco_linsolve_probe.jl` (the single-mech prototype) and `aramco_ffcm2_plog_load.jl`
> (parse/lower coverage) were removed — `bench_linsolver_matrix.jl` supersedes the probe, and parse
> failures surface as BUILD_FAIL rows in the matrix.

## mechanism/

Published mechanisms used by the validation and perf scripts:

- `gri30.yaml` — GRI-30, shared by gas tests and the platinum mechanism
- `ptcombust.yaml` — methane oxidation on platinum, with gas species and reactions from `gri30.yaml`
- `example_data/ammonia-Ru-Ba-YSZ-CSM-2019.yaml` — ammonia synthesis on ruthenium
- `h2o2.yaml` — H2-O2
- `FFCM2.yaml` — FFCM-2
- `AramcoMech3.0.{yaml,MECH,THERM,TRAN}` — Aramco 3.0 (Cantera YAML + original CHEMKIN files)

The platinum, GRI-30 and ruthenium files match the [Cantera 3.2.0](https://cantera.org)
distribution byte for byte. See the [Cantera license](mechanism/Cantera-License.txt)
and the citations in the individual files.

The synthetic mechanisms in [mechanism/interfaces/](mechanism/interfaces/) exercise
surface kinetics, external references, unit conversion and thermodynamic models.
Keep the files together so that the relative references resolve.
The [comparison settings](mechanism/interfaces/cases.yaml) use paths relative to
`examples/mechanism/` and define the initial conditions and tolerances for
[the independent Cantera comparisons](../test/m7/README.md).
