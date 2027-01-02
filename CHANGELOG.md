# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Breaking changes

- All dynamic gas, surface and finite inventory states use **mol**.
  Rebuild callback, checkpoint, tolerance and derivative mappings with
  `state_layout`. Constant-pressure states already used mol.
  [Migration guide](docs/src/mol_state.md).
- Incomplete direct concentration tables, incompatible composition bases and
  initial pressures inconsistent with the ideal gas law now raise errors.

### Added

- Set forward and reverse orders independently. Use `EquilibriumReverse` for
  concentration or activity constants. Inspect local rates with `bulk_rates`
  and reversible cycles with `check_thermodynamic_consistency`.
- Choose implicit, finite or fixed-reservoir solvents. Track signed solvent
  exchange, vary volume with time or composition, and stop at a minimum volume.
  A gas can share its pressure with other phases and occupy the space left in
  a vessel of fixed total volume.
- Define liquid, solid and generic bulk phases with or without gas.
  [Bulk phases](docs/src/bulk.md) describes phase queries and instance IDs.
- Solve independent fixed-volume bulk networks with `BatchReactor`. Query
  amounts, local concentrations and reference inventories by instance.
- `volume` and `reference_volume` specify m³. Physical solution queries
  expose amounts, concentrations, reference inventories, coverages and fractions.
  `solver_abstol` converts legacy absolute tolerances to solver units.
- `import_from_catalyst(...; rate_convention=:catalyst)` honors the network's
  combinatoric convention. The default keeps the original mass action rates.

## [1.5.0] - 2026-11-11

### Added

- `couple(...; site_balance=:eliminate)` computes vacancies from the remaining
  capacity of each fixed site pool. `vacancy_concentration(model, id, u)`
  works with both reduced and explicit state layouts.
- `load_mechanism(...; convention=:cantera)` uses the SI gas constant and reads
  species reference pressures. Existing imports retain their historical defaults.
- An isolated platinum regression compares six isothermal and adiabatic cases
  with Cantera 3.2.0. See [the test instructions](test/platinum/README.md).

- Per-species kinetic-order overrides (`kinetic-order: {SP: val}`) on reaction
  rows: the rate law becomes mass-action over the overrides (unlisted reactants
  keep `ν`) while the ledger keeps stoichiometry. The mapping form is the only
  form — the effective total order is always the per-species sum, never stated
  directly (a scalar form is a loud error). `override: 0` is legal zero-order
  kinetics (the species leaves the rate law but stays in the ledger), and the
  A-factor conversion consumes the effective order (`convert_afactor(A, ctx)`
  2-arg form). Storage: `ReactionMeta.orders`, consumed through the new data
  helpers `rate_powers(rx)` / `effective_order(rx)` — rows without the key
  `rate_powers` returns `rx.reactants` itself, so override-free mechanisms lower
  through exactly the same expressions (verified: parsed constants bit-identical
  on gri30/h2o2, RHS numerically equal to same-source environment noise). Loud
  `load_mechanism` errors: scalar form, non-reactant/unknown keys, negative or
  non-finite values, `three-body`/`falloff` rows, and reversible (`<=>`) rows — with
  `N ≠ Σν` one `k_f` cannot carry the two units the forward
  (`conc^(1-N)·s⁻¹`) and thermodynamic-reverse (`conc^(1-Σν)·s⁻¹`) branches
  demand; hand-built `ReactionData` bypassing the parse-time guard fails loudly
  at lowering with the same reason.

### Changed

- Cantera-YAML species `composition` is optional: an omitted key reads as an
  empty composition (no elements, molecular weight 0), the same as the converter
  dialect's `composition: {}`. The `brusselator.yaml` fixture drops its
  placeholder element compositions — its abstract species X and Y are not
  molecules.

## [1.4.0] - 2026-11-07

### Added

- Negative product stoichiometric coefficients in Cantera-YAML equations (the
  KPP/MCM ensemble-bookkeeping dialect, e.g. NCAR MM's `A + 2.0 B => 1.0 A -
  2.0 XAOO`): a whitespace-bounded `-` separates product terms like `+` does,
  and explicit per-term signs (`B + -2.0 XAOO`) are accepted. Semantics: the
  rate law stays mass-action over the reactants only; a negative product
  coefficient contributes a negative stoichiometric term to that species' ODE
  (`d[XAOO]/dt = -2·rate`). Two loud guards: reactant-side coefficients must
  stay positive (rate law + A-factor unit conversion consume Σν_reactants),
  and negative product stoichiometry must be irreversible (`=>`) — reverse
  mass-action over the products would divide by a concentration.
- `build_problem(...; jac=true, param_vjp=true)` attaches a generated `vjp_p`
  (plus the state `vjp` needed for routing) so the adjoint parameter gradient
  skips SciMLSensitivity's AD tape — assembled from Sᵀλ and per-reaction local
  ForwardDiff over θ-explicit rate kernels (no parameter-Jacobian
  materialization). Falls back loudly (warning) when not attachable:
  energy/pressure-ODE states, the non-sharded jac path, uncovered tunables. v1
  leaves the T-parameter gradient column zero by design (opaque keq/PLOG
  evaluators are not Dual-generic); temperature sensitivity keeps the default
  channel. Measured: GRI30 first gradient 66.5 CPU-s vs 1913 CPU-s baseline
  (29×; CPU time, 1-core).

### Changed

- Test environment: temporary compat cap `EnzymeCore = "0.8.20 - 0.8.26"` via a
  test-target entry. EnzymeCore 0.8.27 (registered 2026-11-04) removed
  `EnzymeRules.has_easy_rule`, which DiffEqBase 7.21.6's Enzyme ext still extends —
  any fresh test-env resolve that includes SciMLSensitivity fails to precompile. The
  cap keeps CI resolvable until upstream (EnzymeCore ≥ 0.8.28 or DiffEqBase ≥ 7.21.7)
  fixes it; lift it then. No effect on the package's runtime dependencies.

## [1.3.0] - 2026-11-06

### Added

- Native `default-efficiency` support for `three-body` and `falloff` reactions in the
  Cantera-YAML parser: unlisted third bodies take the row's `default-efficiency` instead
  of an implicit 1.0 (converter output uses `default-efficiency: 0.0` on
  catalyst-preservation rows). Key absent → 1.0 → previous sparse-dict behavior
  bit-identically; a non-1.0 default materializes the efficiencies dict over all phase
  species, matching lowering's resolved α vectors.

- Species names in Cantera-YAML equations may now contain underscores
  (WRF `O1D_CB4`-style). A strict superset of the previous charset:
  underscore names were unparseable before, so no existing name changes
  meaning.

### Changed

- Internal: `_convert_A` merged into `convert_afactor` (the two bodies were identical;
  `convert_afactor` remains the public, handler-facing name — no API change).

## [1.2.0] - 2026-10-12

### Added

- Adjoint-gradient applications of the v1.1.0 channel (examples + docs; the package
  itself gains no new dependencies):
- `examples/demos/fit_parameters.jl` — adjoint-gradient parameter fitting demo:
  Optimization.jl Adam over log-space rate constants recovers them from noisy
  synthetic data on the toy mechanism (no hand-written optimizer loop).
- `examples/atmospheric/mcm_sensitivity.jl` — adjoint sensitivity ranking demo for
  the MCM box model under frozen photolysis: one reverse pass differentiates O₃ at
  the final time w.r.t. all ~5600 thermal rate constants; includes a finite-difference
  cross-check, elasticity ranking, and first-order uncertainty propagation.
- Examples environment: ADTypes / Optimization / OptimizationOptimisers /
  SciMLSensitivity / Zygote / ReverseDiff dependencies with compat bounds.

### Changed

- Internal docstrings/comments rewritten in descriptive language (internal
  phase/spec/task-number references removed).

## [1.1.0] - 2026-10-10

### Added

- Adjoint (reverse-mode) gradients on both `build_problem` paths, verified against
  analytic gold: the reaction-sharded `jac!` accepts the dense `AbstractMatrix` buffer
  SciMLSensitivity's reverse pass hands it (dispatch-shadowed; the sparse hot path is
  byte-identical).
- `flat_params(prob)` / `flat_to_mtk(prob, v)` — the verified parameter-gradient
  channel (`remake(p=Vector)` is broken on this ModelingToolkit version; a raw Vector
  fed to the generated RHS is silently wrong — the helpers route around both, and their
  docstrings + README "Adjoint gradients" record the pinned recipe).
- `state_index(sys, name)` — symbol-indexed objectives; the lowered state order is
  ModelingToolkit's, not species-id order.
- Golden adjoint test suite (`test_adjoint.jl`, `test_adjoint_sensitivity.jl`):
  u₀ and parameter gradients vs independent ForwardDiff gold + pinned literals, on both
  paths. SciMLSensitivity/Zygote et al. are test-target extras only; `[deps]` is
  unchanged.

## [1.0.0] - 2026-10-05

Initial release.

### Added

- Mechanism data layer on a unit-aware quantities layer (`ChemUnits`, built on
  DynamicQuantities): `SpeciesData` with NASA7 two-range thermo, `ReactionData`
  with stoichiometry and metadata.
- `load_mechanism(path)` parsing the Cantera-YAML subset emitted by `ck2yaml`,
  plus KPP/MCM converter dialect extensions (constant-cp thermo,
  `activation-energy: K`, `quantity: molec`); A-factors and activation energies
  are unit-converted at parse time.
- Built-in rate laws: elementary Arrhenius (with NASA7-based
  equilibrium-constant reverse rates), three-body, falloff
  (Lindemann / Troe / SRI), and pressure-dependent Arrhenius (PLOG).
- Extensible rate-law protocol: custom rate types plug in via
  `rate_type_handlers`; demonstrated on MCM-style sigmoid expressions in the
  examples.
- Four batch-reactor modes behind `BatchReactor(mech; mode=...)`: `:kinetic`
  (pure isothermal kinetics), `:fixedT` (isothermal, ideal-gas pressure as an
  observed output), `:adiabatic_constV` (T as a state, U conserved),
  `:adiabatic_constP` (moles as states, H conserved).
- Configurable lowering via `MechanismConfig` (energy / constraint / EOS /
  reverse-rate / state-basis switches) and selectable Jacobian strategies
  (`:auto`, `:reaction_sharded`, `:mtk`, `:none`).
- Solve API (`build_problem`, `simulate`) on ModelingToolkit/Catalyst lowering
  and OrdinaryDiffEq solvers, with solver and linear-solver guidance for stiff
  chemistry (FBDF; KLU / UMFPACK / dense LU / MUMPS trade-offs documented).
- Large-mechanism support: shared third-body-efficiency variables, PLOG
  lowering, and reaction-sharded Jacobians — parsed and solved up to Aramco 3.0
  (581 species) and FFCM-2.
- Validation harness against Cantera (`examples/validation/`): a per-mechanism
  ignition-delay workflow and combined-species trajectories (GRI-30 Δt_ign
  0.065%, FFCM-2 0.168%, Aramco 3.0 0.333%); PLOG rate constants validated
  against Cantera in the test suite.
- Minimal dependency footprint: the package depends only on what `src/` uses;
  example scripts (plotting, benchmarks, validation) run in their own `examples/`
  environment.
- Documentation site with automated deployment: getting started, ignition and
  atmospheric box tutorials (diurnal photolysis), mechanism format, solver
  guide, validation, performance, and full API reference.

[unreleased]: https://github.com/VANvonZHANG/ChemMechSim.jl/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/VANvonZHANG/ChemMechSim.jl/releases/tag/v1.0.0
