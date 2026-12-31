# Mechanism format

Use `load_mechanism(paths...)` for a gas alone or a shared ideal gas and its
ideal surfaces. See [Gas, wall and aerosol chemistry](interfaces.md) for
geometry, initial states and joint integration. Pure gas files can also use
the KPP/MCM converter extensions below.

The reader resolves local and external phase, species and reaction sections.
It applies `all`, `none`, `declared-species`, `skip-undeclared-elements` and
`skip-undeclared-third-bodies` to the selected phases. Local units override
section and file units. The dimensions of a surface pre-exponential factor
depend on gas orders in mol/m³ and surface orders in mol/m².

## Thermodynamic conventions

Existing single-file gas-only calls keep the legacy gas constant
(`R_GAS = 8.314` J/(mol K)) and reference pressure (`P_STD = 100000` Pa).
Multiphase inputs use `:cantera` by default, including when selecting only
their gas. You can choose either convention when loading the file.

```julia
mech = load_mechanism("examples/mechanism/gri30.yaml"; convention=:cantera)
mech.gas_constant        # R_SI = 8.31446261815324 J/(mol K)
mech.reference_pressure  # 101325 Pa for this file
```

In this mode the loader reads each selected species' `thermo.reference-pressure`
in Pa, bar or atm, defaulting to 1 atm. All entries must represent one pressure
for the ideal-gas phase. The reactor's initial pressure is a separate input.
The selected gas constant also applies to activation energies given in kelvin,
the EOS, gas kinetics and the imported surface reactions. Both constants
come from the loader convention and the standard thermodynamic fields.

For a hand-built mechanism pass `gas_constant=R_SI, reference_pressure=101325.0`
to `Mechanism`. Numeric `KcData(rx, mech)` inherits both values. For standalone
functions without a mechanism, pass `R=mech.gas_constant` to the molar thermodynamic
functions, PLOG functions or the generic `rate_constant` when needed.

## Document structure

```yaml
units: {length: cm, time: s, quantity: mol, activation-energy: cal/mol}

phases:
- name: gri30
  thermo: ideal-gas
  # species: list of species names (order fixes the 1-based SpeciesID)
  # elements: optional — the KPP/MCM converter omits it

species:
- name: CH4
  composition: {C: 1, H: 4}   # omit only for abstract species in legacy gas files
  thermo: …            # NASA7 two-range polynomial

reactions:
- equation: CH4 + O2 <=> CH3 + HO2
  rate-constant: [A, b, Ea]
  # type: elementary (default) | three-body | falloff | pressure-dependent-Arrhenius
  # duplicate: true  (bookkept on ReactionMeta)
  # three-body/falloff rows: efficiencies: {SP: α, …} and default-efficiency: α
  #   (every species the map does not list uses default-efficiency, 1.0 unless set)
```

- `units` drives unit conversion of A-factors and activation energies at parse time
  (`convert_afactor`, `ea_to_J_per_mol`).
- Species `composition` determines `molecular_weight`. The legacy gas reader allows
  omitted composition and treats it as empty, with no elements and
  molecular weight 0 — the same as the converter dialect's `composition: {}` (fine for
  concentration-based `:kinetic` runs; the EOS / mass-fraction state bases need the
  molecular weight).
- Gas and surface thermodynamics support NASA7, NASA9, Shomate, constant-cp
  and piecewise-Gibbs. Query `cp`, `enthalpy`, `entropy` and `gibbs` with
  `(mech, species_name, T; phase=phase_name)`. Units are J/(mol K) for heat
  capacity and entropy, J/mol for enthalpy and Gibbs energy. The legacy gas
  reader preserves the empty constant-cp placeholder used in MCM files.

## Surface reactions

An `ideal-surface` declares `site-density` and one adjacent ideal gas. Species
occupy one site by default or the value of `sites`. The reader recognizes
`interface-Arrhenius` and `sticking-Arrhenius` from the type or rate fields.
Supported modifiers include explicit orders on irreversible rows, coverage
dependencies (linear or up to fourth-order energy terms), `sticking-species`
and `Motz-Wise`. A row setting overrides the phase setting. Reversible rows
use the same corrected forward coefficient to obtain the reverse coefficient.
Preserve `duplicate: true` on each member of a duplicate pair.

## Gas reactions

| YAML `type` | ChemMechSim type |
|---|---|
| `elementary` (default) | `ElementaryArrhenius` |
| `three-body` | `ThirdBodyArrhenius` |
| `falloff` (Lindemann or Troe) | `LindemannFalloff` / `TroeFalloff` |
| `pressure-dependent-Arrhenius` | `PlogRate` |

`ChebyshevRate` exists as a data-layer struct but is **not parsed** today.

`three-body` and `falloff` rows accept the Cantera `efficiencies` map (species →
third-body enhancement factor α); `default-efficiency` (default `1.0`) sets α for
every species the map does not list.

Use the declared species names in equations. Separate terms with a spaced
` + ` to distinguish the separator from charge suffixes. Reversible gas
reactions use the selected thermodynamic models to compute `K_c`.

## Negative product coefficients (ensemble bookkeeping)

The product side may carry **negative stoichiometric coefficients** — the
KPP/MCM-dialect form used for ensemble/bookkeeping species (e.g. NCAR MM's X*OO
radicals, consumed by the reaction that creates the observable products):

```yaml
- equation: A + 2.0 B => 1.0 A - 2.0 XAOO     # XAOO consumed as an ensemble member
  rate-constant: {A: 1.0e-12, b: 0.0, Ea: 0.0}
```

A whitespace-bounded `-` separates product terms exactly like `+` does, and an
explicit per-term sign (`B + -2.0 XAOO`) is accepted too; species names contain
no spaces, so this can never split a hyphenated name like `C4H5-2`. Semantics:
the rate law is mass-action over the **reactants only**, and a negative product
coefficient contributes a negative stoichiometric term to that species' ODE
(`d[XAOO]/dt = -2·rate` above), mirroring how the NCAR MM gear integrator
accumulates `ct += sc·rt`. Two restrictions, both loud errors rather than
silent mis-lowering: reactant-side coefficients must stay positive (the rate
law and the A-factor unit conversion both consume Σν_reactants), and reactions
with negative product stoichiometry must be **irreversible** (`=>`) — a reverse
rate is mass-action over the forward products, and a negative exponent would
divide by a concentration.

## Per-species kinetic-order overrides

A reaction row may carry a **per-species reaction order** mapping that overrides
the stoichiometric exponent in the rate law — mass action over `rate_powers`
instead of `ν`:

```yaml
- equation: XO2 + NO => NO2 + XO            # WRF-peroxy: forward order 2 on XO2 alone
  rate-constant: {A: 2.7e-12, b: 0.0, Ea: 0.0}
  kinetic-order: {XO2: 2.0}
```

The mapping form is the **only** form: the effective total order `N` is always
the per-species sum (override where given, stoichiometric `ν` for the rest) and
is **never stated directly**. `N` and the mass-action powers cannot disagree by
construction. Semantics:

- **Rate law only** — the ledger (stoichiometric ODE terms, `K_c`, energy) keeps
  `ν`; a species with override `0` leaves the rate law but stays in the ledger
  (legal zero-order kinetics).
- The A-factor unit conversion consumes `N` (a `conc^(N-1)·s⁻¹` rate constant),
  so `A` converts consistently with the overridden rate law.
- Rows without the key lower **bit-identically** to before — `rate_powers`
  returns the reactants map itself when no override exists.

Restrictions, all loud `load_mechanism` errors (no silent mis-lowering):

| Rule | Reason |
|---|---|
| mapping only — a scalar `kinetic-order: 2` is rejected | `N` is derived, never stated |
| keys must be **reactants** of the row | products/unknown species have no exponent to override |
| values finite and ≥ 0 | negative powers would divide by a concentration |
| not on `three-body` / `falloff` rows | the `[M]_eff` factor is not a per-species power |
| not on reversible (`<=>`) rows | the thermodynamic reverse `k_f/K_c` needs mass-action stoichiometry — one `k_f` cannot carry the two units `conc^(1-N)·s⁻¹` (forward) and `conc^(1-Σν)·s⁻¹` (reverse) |

The last row is the one subtlety: with `N ≠ Σν`, a thermodynamic reverse is
unit-inconsistent, so `<=>` + `kinetic-order` is rejected; use an irreversible
row (`=>`) or a programmatic `ExplicitReverse` policy (its `k_r` is independent).

Programmatic side: overrides live on `ReactionMeta.orders`; `rate_powers(rx)`
returns the per-species powers and `effective_order(rx)` their sum — the single
source the lowering consumes. Custom rate-law handlers receive the precomputed
order on the parse context (`convert_afactor(A, ctx)` reads `ctx.effective_order`).

## Extend gas rate types

Multiphase and `:cantera` imports reject unsupported kinetic fields or rate
types in selected reactions. The legacy gas reader retains its aggregated
warning for unhandled types. Register a parser with `rate_type_handlers`.

```julia
mech = load_mechanism("mcm.yaml";
    rate_type_handlers = Dict("Arrhenius-Photo" => my_parser))
```

with handler signature `(rxn_dict, reactants, name_to_id, ctx) -> AbstractKinetics`
(entries override built-ins; use `convert_afactor` / `ea_to_J_per_mol` on `ctx`).
The worked end-to-end case — two MCM rate types, `zenith-angle-photolysis` and
`sigmoid-branching`, parsed example-side — is
`examples/atmospheric/tools/mcm_rate_types.jl`, driven by
`examples/atmospheric/mcm_box.jl`.

## Fixtures in this repository

`examples/mechanism/` carries published mechanisms used by the validation and
performance scripts: `gri30.yaml` (GRI-30), `h2o2.yaml` (H2-O2), `FFCM2.yaml`
(FFCM-2), `AramcoMech3.0.{yaml,MECH,THERM,TRAN}` (Aramco 3.0, Cantera YAML plus the
original CHEMKIN files).
