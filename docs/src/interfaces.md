# Gas, wall and aerosol chemistry

Read gas and surface reactions from Cantera YAML or use `ChemMechSim.Interfaces` to define them in Julia.
Each wall or particle population owns its inventory. All instances share the gas and a
single temperature. The default solve is isothermal. Choose `energy=:adiabatic` to let
the temperature evolve in a closed, constant-volume reactor. Only gas species contribute
to the third-body concentrations and the heat capacity.

## Load a Cantera surface mechanism

Run from the repository root with the original Cantera files in `examples/mechanism`.
Julia resolves the reference to `gri30.yaml` inside `ptcombust.yaml`.
The loader returns a `Mechanism` before you choose a geometry or a temperature.

```julia
using ChemMechSim

m = load_mechanism("examples/mechanism/ptcombust.yaml")
phases(m)                                  # ["gas", "Pt_surf"]
length(reactions(m; phase="gas"))          # 186
length(reactions(m; phase="Pt_surf"))      # 24
gibbs(m, "PT(S)", 900.0; phase="Pt_surf")  # J/mol

r = BatchReactor(m; surfaces=[(phase="Pt_surf", area_per_volume=100.0)],
                 energy=:adiabatic)
sol = simulate(r, (0.0, 1.0); temperature=900.0, pressure=101325.0)
theta = surface_coverages(r, :Pt_surf, last(sol.u))
rates = surface_rates(r, :Pt_surf, last(sol.u))
```

The gas declares 300 K and the surface declares 900 K. The warning reports both
and the common temperature used for the solve. This example heats the gas above
3000 K, outside some fitted temperature ranges. Use it for numerical comparisons.
The default `energy=:isothermal` keeps temperature fixed. Pass that temperature
to `surface_rates` when querying an isothermal solution.

Each surface rate record identifies the original reaction and reports forward,
reverse and net progress in mol/(m² s). Use `gas_rates(m, C, T)` with gas
concentrations in declaration order for mol/(m³ s). Area per reference volume
enters the gas balance once. The reactor computes reverse rates for reversible
rows from the standard Gibbs energies of both phases.

### Choose the phases and geometry

`load_mechanism(path; phase="gas")` selects only the named gas.
`phase="Pt_surf"` also loads its adjacent gas. A mechanism with several
independent gases requires an explicit selection. Inspect `m.phase_models`,
`m.connections`, `m.gas_state`, `m.surfaces`, `m.gas_rows` and `m.excluded`
to trace the selection and the source rows.

List the surface instances to install on the reactor. An empty list runs only
the gas. Omitting `surfaces` for a multiphase mechanism raises an error.
For several input files, put the gas file first. Repeated gas definitions
must agree after unit conversion. All instances share that gas.

```julia
files = joinpath.("examples/mechanism/interfaces", ["air.yaml", "carbon.yaml", "oxide.yaml"])
m = load_mechanism(files...)
r = BatchReactor(m; surfaces=[
    (id=:fine,   phase="carbon", radius=5e-8, number_density=5e13),
    (id=:coarse, phase="carbon", radius=5e-7, number_density=5e11),
    (id=:mineral, phase="oxide", area_per_volume=2.0)
])
u = initial_state(r; temperature=300.0, pressure=101325.0,
                  X=Dict("O3"=>1e-5, "O2"=>0.99999),
                  coverages=Dict(:fine=>Dict("V"=>0.8, "O3X"=>0.2)))
prob = build_problem(r, u, (0.0, 10.0))
sol = simulate(r, (0.0, 10.0); u0=u)
```

Use either area per volume (m⁻¹) or radius (m) and number density (m⁻³).
Spheres contribute `4πr²N`. Give repeated instances distinct IDs and use
those IDs in `coverages`. Each has its own capacity and inventory.

### Initialize and diagnose

- Pass the same initial inputs to `initial_state`, `build_problem` or `simulate`.
  Explicit inputs take priority over the YAML state. Unspecified instances use
  their own declared coverages. Missing compositions or coverages raise an
  error when initializing the reactor.
- Use either normalized mole amounts `X` or mass amounts `Y`. The reactor
  normalizes them and uses the final initial temperature and pressure.
  Alternatively supply `concentrations` for every gas species in mol/m³
  and omit pressure and composition. The initial state dictionary holds
  inventories per reference volume and carries its resolved temperature.
- The default `site_balance=:explicit` retains all surface species. Supply a
  complete coverage sum of one. Unlisted species start at zero. To identify
  a vacancy, pass `vacancies=Dict("Pt_surf"=>"PT(S)")` to the loader. The
  reactor can then fill the remainder or use `site_balance=:eliminate`.
- Keep the referenced files together or pass `data_dirs` to the loader.
  The loader checks the referring directory first, followed by `data_dirs`
  and the directories in `CANTERA_DATA`. A failed row includes its source
  section and index or ID. Resolve missing references and conflicting gas
  definitions in the original files.

Run `examples/interfaces/cantera_batch.jl` and
`examples/interfaces/cantera_particles.jl` with `julia --project=.`.
See `test/m7/README.md` for the Cantera reference generator and offline comparisons.

## Add a wall in Julia

Run this example from the repository root. The gas mechanism has 29 reactions.
The two wall coefficients illustrate the API and have no material-specific calibration.

```julia
using ChemMechSim
using ChemMechSim.Interfaces
using OrdinaryDiffEq: Rodas5P

gas = load_mechanism("examples/mechanism/h2o2.yaml")
air = GasPhase(:air, gas)
H = Gas(air, :H)
solid = SurfacePhase(:solid, site_density=2.7063e-5)
v = Vacancy(solid)
Hs = Adsorbate(solid, :H, composition_of=H)
exchange = Interface(:hydrogen, adjacent=(air,), surface=solid, reactions=[
    InterfaceReaction(:adsorb, [H=>1, v=>1], [Hs=>1], Sticking(H, 0.2)),
    InterfaceReaction(:desorb, [Hs=>1], [H=>1, v=>1], Desorption(10.0))
])
wall = InterfaceInstance(:wall, exchange, area_per_volume=1.0)
model = couple(air, [wall]; mode=:kinetic)

gas_u0 = Dict(sp.name => 0.0 for sp in gas.species)
merge!(gas_u0, Dict("H"=>2.7e-5, "H2"=>0.1, "O2"=>0.05, "AR"=>13.4))
u0 = initial_state(model, gas_u0; coverages=Dict(:wall=>Dict(Hs=>0.0)))
sol = simulate(model, (0.0, 1e-4); u0, temperature=900.0, solver=Rodas5P(),
               reltol=1e-9, abstol=1e-18)
d = diagnostics(model, sol.u[end], sol.t[end]; temperature=900.0, instance_id=:wall, gas=H)
d.coverages[Hs]
```

The final hydrogen coverage is about 0.01949. Run `julia --project=. examples/interfaces/wall.jl`
to print the coverage and the site residual. For an isothermal wall, pass the same temperature
in kelvin to the solve and to `diagnostics`. The diagnostic steps include the area flux `j`,
volume rate `R`, and signed source terms `νR` for reactions that consume or release the
selected gas. Net desorption gives
a negative `gamma_net`. Zero area, zero gas concentration, or an unspecified molecular weight
makes this ratio `missing`.

## Solve for the temperature

To run the hydrogen wall above adiabatically, change the energy mode and build a
fresh initial state. Either vacancy representation works with either energy mode.

```julia
closed = couple(air, [wall]; energy=:adiabatic, site_balance=:eliminate, checks=true)
initial = initial_state(closed, gas_u0)
hot = simulate(closed, (0.0, 1e-4); u0=initial, temperature=900.0,
               solver=Rodas5P(), reltol=1e-9, abstol=1e-18)
iT = state_index(extract_system(closed), "T")
T_end = hot.u[end][iT]
wall_end = diagnostics(closed, hot.u[end], hot.t[end]; instance_id=:wall, gas=H)
```

Both `simulate` and `build_problem` take the initial temperature in kelvin via
`temperature`. Leave `T` out of `u0` and `params`. The solver advances one temperature
state alongside gas, surface and finite inventory amounts in mol. Diagnostics use
the temperature in the supplied state. Passing a second temperature raises an error.

For a gas source ``S_i = dC_i/dt`` in mol/(m³ s), the internal energy per volume
and temperature equation are

```math
U_g/V = \sum_i C_i (h_i - RT), \qquad
\frac{dT}{dt} = -\frac{\sum_i (h_i-RT) S_i}{\sum_i C_i (c_{p,i}-R)}.
```

Here ``R`` is the mechanism's gas constant. Each sum runs over the gas species.
Each source includes the active gas reactions
and every wall or particle contribution, with the area conversion already applied.
Replacing a gas row removes its original contribution to both concentration and
energy. The solid and adsorbed layer store no energy in this model. No separate
heat of adsorption enters the equation. A pure surface rearrangement therefore
leaves the gas temperature unchanged. Use a different energy model if catalyst
thermal inertia, heat transfer or a separate solid temperature matters.

Supply thermodynamic data for every gas species. Set the gas constant and thermochemistry
on the mechanism before coupling. The default convention and `convention=:cantera`
both work. Initial temperature and gas heat capacity per volume must be finite
and positive. The temperature equation checks both during integration, even if
the solver ignores `isoutofdomain`. Fixed baths and steps with unknown or nonzero
external exchange are incompatible with a closed reactor.

With interfaces, keep `mode=:kinetic`, the default `jac_strategy=:none` and
`param_vjp=false`. This path has no pressure state or EOS. With no instances,
`couple(air, []; energy=:adiabatic)` returns the ordinary gas-only
`:adiabatic_constV` system. Follow its existing convention of setting `u0["T"]`.

### Check the energy balance

Run `julia --project=. examples/interfaces/adiabatic_wall.jl` for a wall that
converts two idealized isomers. There are no gas reactions. A wall area per
volume of 2 m⁻¹ and a capture velocity of 0.5 m/s give a first-order loss of
1 s⁻¹. With equal molar heat capacities of 3R and an internal energy difference
of R × 600 K, the gas warms from 600 K to 772.932943 K in two seconds.

Run `julia --project=. -e 'using Pkg; Pkg.test()'` to check the analytical
heating and cooling trajectories, the inactive wall and the coupled balances.
The catalytic test replaces one gas row, keeps another active and splits the
wall into two half-area instances. It checks internal energy, elements, sites
and the instantaneous rates in both vacancy representations.

On Julia 1.12.7 the largest temperature error in the three analytical cases
was 5.70 × 10⁻¹⁰ K. With the wall switched off, every initial derivative
was exactly zero. The four catalytic configurations reached 1193.134699 K
from 600 K in one second. Over the 21 samples per configuration, the maximum
internal energy drift divided by the initial heat capacity per volume times
initial temperature was 3.81 × 10⁻¹³. The maximum relative site and element
residuals were 2.78 × 10⁻¹⁶ and 4.44 × 10⁻¹⁶. The full platinum comparison
uses a separate environment described in `test/platinum/README.md`.

## Specify the initial inventory

Give one gas concentration in mol/m³ for every species. For each instance, give the initial
fraction of sites occupied by each adsorbate. Unspecified adsorbates start empty.
An adsorbate with `sites=2` at coverage 0.6 starts with 0.3 times the site capacity in mol/m³.
By default (`site_balance=:explicit`), vacancies occupy their original solver slots.

Set `area_per_volume` in m⁻¹ and `site_density` in mol/m². Their product gives the fixed
capacity in mol/m³. Both `state_index(model, :wall, Hs)` and
`state_index(extract_system(model), "H")` locate amounts in mol. Use
`inventory` for a reference inventory, `concentration` for gas concentration
or surface density, and `coverage` for a site fraction. See [the migration guide](mol_state.md).

### Eliminate redundant vacancy states

For a fixed site density and area, choose `site_balance=:eliminate` to remove one
unknown per site pool. Using the wall and gas above, rebuild the initial state
for the new layout.

```julia
reduced = couple(air, [wall]; site_balance=:eliminate)
initial = initial_state(reduced, gas_u0)
result = simulate(reduced, (0.0, 1e-4); u0=initial, temperature=900.0, solver=Rodas5P())
free = vacancy_concentration(reduced, :wall, result.u[end])
```

Each rate evaluation derives the free sites as capacity minus the sum of each
adsorbate's concentration times its site count. Rate laws see zero free sites
when a solver trial stage exceeds capacity. The domain check rejects steps that
exceed capacity beyond numerical tolerance. Surface inventories are never renormalized.

`Vacancy` remains valid in reaction definitions and diagnostics. Read its concentration
in mol/m³ with `vacancy_concentration(model, id, u)` in either layout. A derived vacancy
has no `state_index`. Recompute indices after changing the layout.

### Fixed baths

To hold a reactant concentration constant, create
`feed = Bath(:feed, composition_of=H, concentration=2.7e-5)`. Declare
`adjacent=(air, feed)` and replace `H` with `feed` in the wall steps and sticking law.
The bath contributes to `step.exchange` and has no differential equation.
Use fixed baths only with the isothermal energy mode.

## Oxidize benzo[a]pyrene on soot

Run `julia --project=. examples/interfaces/soot_ozone.jl` from the repository root
to print a CSV summary. To inspect a single exposure, use the same project in Julia.

```julia
include("examples/interfaces/soot_ozone.jl")
wet = SootOzone.expose(ozone_ppb=100, rh=0.25)
SootOzone.half_life(wet)              # seconds
SootOzone.sample(wet, 60.0)
closed = SootOzone.expose(boundary=:closed, rh=0.25, area=0.1)
fast = SootOzone.expose(kinetics=:equilibrium, rh=0.25)
```

The default exposure holds ozone and water vapor constant for 600 s.
`boundary=:closed` lets adsorption and desorption change both gas concentrations.
`area` is the soot area per volume of air in m²/m³ and defaults to 0.001.
`half_life` returns `missing` if more than half the initial benzo[a]pyrene (BaP)
remains at the end of the run.

Ozone and water compete for the same initially empty sites. BaP starts in a
separate finite inventory. Each oxidation consumes one adsorbed ozone and one
BaP, frees one site and increments the conversion count. The products are
unresolved. The `:lumped` step tracks BaP and ozone equivalents and leaves
elemental closure unverified. Adsorption and desorption use strict balance.

The soot parameters follow [Shiraiwa, Garland and Pöschl (2009), sections 3.1.1
and 4.1 and Table 5](https://acp.copernicus.org/articles/9/9571/2009/acp-9-9571-2009.pdf#page=9).
The example isolates the ozone, water and PAH system at 298 K and 101300 Pa.
It assumes a saturation vapor pressure of 3150 Pa, so `rh=0.25` gives 787.5 Pa
of water vapor. Thermal speeds use the gas masses below.

| Gas | Molar mass (kg/mol) | Clean surface sticking probability | Residence time (s) |
|:----|--------------------:|-----------------------------------:|-------------------:|
| O₃  | 0.048 | 0.001  | 10 |
| H₂O | 0.018 | 0.0004 | 0.0001 |

Each site occupies 0.17 nm². The initial BaP loading is 10¹⁴ molecules/cm².
The SLR1 oxidation constant of 2.7 × 10⁻¹⁷ cm²/(molecule s) converts to
1625.98 m²/(mol s). The example builds a volume `Coefficient` of `K / area`
for each exposure because both reactant stocks are stored per volume.
Rebuild the exposure when changing area.

With `kinetics=:equilibrium`, a single step replaces both exchange pairs and
oxidation. At fixed gas concentrations it uses the competitive Langmuir
coverage `x / (1 + x + y)`, where each gas contributes its clean adsorption
flux times its residence time divided by the site density. Here `x` is the
ozone contribution and `y` is the water contribution. This approximation
omits the time to fill the sites and the effect of reaction on ozone coverage.
It requires a constant bath. Both descriptions claim `path_id=:ozone_on_soot`,
so combining them on one interface raises an error.

At 100 ppb ozone in a dry bath, the equilibrium approximation gives a BaP
half-life of 158.68 s. Explicit exchange gives 168.10 s dry and 191.02 s at
25% RH. Section 4.1 reports 168 s and 188 s. The humid result is 1.6% higher.
The reason for this difference is unresolved. In the humid closed box with
0.1 m²/m³, the predicted half-life increases to 200.41 s.

Two observations help interpret the output.

* **Saturation.** The maximum first-order BaP loss rate is `K * SITES` at full
  ozone coverage. The dry half-life approaches the corresponding 43.64 s
  lower bound, reaching 43.79 s at 100000 ppb in a high-concentration test.
* **Aging.** In the dry 100 ppb bath the initially clean surface takes up ozone
  while the oxidation rate is still zero. As BaP runs out, `gamma_net` falls
  from 1.61 × 10⁻⁵ at 60 s to 1.54 × 10⁻⁶ at 600 s. `uptake` measures adsorption
  minus desorption, while `oxidation` measures BaP conversion. Both rates are
  in mol/(m³ s). The equilibrium volume law has no resolved sites or area
  flux, so it reports `missing` for coverages and `gamma_net`.

Run `julia --project=. test/interfaces/soot_ozone.jl` to check eight exposures.
The independent SciPy calculation uses molecular number densities and reconstructs
the closed gas from conserved totals. It checks Radau against BDF before writing
the temporary CSV. See [Validation](validation.md) for Python setup and offline replay.

## Capture a gas without tracking sites

For a known capture probability, use a separate model with a finite local inventory.

```julia
particle = Inventory(:retained, composition_of=H)
loss = InterfaceReaction(:loss, [H=>1], [particle=>1], Uptake(H, LocalGamma(0.01)))
capture = Interface(:capture, adjacent=(air,), reactions=[loss])
dust = InterfaceInstance(:dust, capture, area_per_volume=0.01, film=GasFilm(1.0))
model = couple(air, [dust])
u0 = initial_state(model, gas_u0; inventories=Dict(:dust=>Dict(particle=>0.0)))
prob = build_problem(model, u0, (0.0, 1.0); temperature=900.0)
```

`LocalGamma` allows a gas film with a positive transfer speed in m/s. Parallel channels
on one instance share one film per gas. Use `EffectiveGamma` for a far-field probability
or `Velocity` for a capture speed in m/s. Both exclude an extra film. The collision speed
uses the molar mass in kg/mol and the Cantera gas constant 8.31446261815324 J/(mol K).

For mutually exclusive products of one capture event, give each step the same
`path_id` and `Uptake` law. Set `branch_weight` on every step. The weights must sum
to one. Each branch receives its share of the captured molecules before division
by the number of molecules consumed per reaction. Parallel capture events use
distinct paths and share the film on their instance.

## Share one material across particle sizes

Run `julia --project=. examples/interfaces/aerosol.jl` for a closed gas with two
sizes of spherical particles. To inspect the individual steps, run the following
from the repository root.

```julia
include("examples/interfaces/aerosol.jl")
(; model, sol, A, temperature) = aerosol()
fine = diagnostics(model, sol.u[end], sol.t[end]; instance_id=:fine, gas=A, temperature)
hits = diagnostics(model, sol.u[end], sol.t[end]; source_id=:er, gas=A, temperature)
[(s.instance_id, s.j, s.R) for s in hits.steps]
```

Each size uses `radius` in m and `number_density` in particles/m³. The area density
is `4π * radius^2 * number_density`. You can also supply `area_per_volume` directly.
Both sizes share the gas and the reaction declarations. Each has its own vacancy,
adsorbates and finite inventories. Use `species=[...]` on an interface to include
an inert adsorbate that occupies sites.

The Langmuir–Hinshelwood step uses `SurfaceMassAction(1e5)`. Its coefficient in
m²/mol/s multiplies the two adsorbate densities in mol/m². The Eley–Rideal step
uses `DirectHit(A, Bs, 0.04)`. Its probability multiplies the collision flux of
gas A and the fraction of sites occupied by B. Both steps can run on a full surface.

### Orders and activation energies

Use `orders=Dict(v=>1.0)` on an `InterfaceReaction` to override just the vacancy
power. A reaction consuming two vacancies can still be first order in vacancy.
The other reactants retain their stoichiometric powers. Use `coverage_energy` to
change the barrier independently of those powers.

```julia
(; As) = aerosol_chemistry()
law = SurfaceMassAction(3.7e21; Ea=67400.0, coverage_energy=Dict(As=>-6000.0),
                        length_unit=:cm, quantity_unit=:mol)
```

Here the activation energy is `67400 - 6000 * θ_A` in J/mol. The prefactor multiplies
`T^b` with temperature in K. Length may be `:m` or `:cm`. Amount may be `:mol`,
`:kmol`, `:molec` or `:molecule`. A unit-bearing prefactor already supplies its units.
For a numeric prefactor the conversion to SI is `L^(3ng + 2ns - 2) * Q^(ng + ns - 1)`,
where L is metres per input length, Q is input amount units per mol, and ng and ns
are the gas and surface orders. Sticking and direct hits use dimensionless probabilities.

## Couple an existing source

Use `AreaFlux(j)` for a complete mol/m²/s flux, `VolumeRate(R)` for a complete
mol/m³/s rate, or `Coefficient(k, Dict(H=>1))` for a first-order volume loss.
Only area rates are multiplied by the area density. An interface with only volume
rates and no sites can omit geometry.

For example, `couple(air, instances; replaces=Dict(12=>:capture))` delegates gas
row 12 to steps declaring `source_id=:capture`. Verify the original row identity
before coupling. The other gas rows keep their numbers and parameter names.
No replacement row is evaluated or counted in the base gas source.

The default balance check requires elements, charge and site conservation.
For a lumped mechanism without element data, pass `balance=:lumped`, a `reason`,
and `families=Dict(:X=>Dict(A=>1, B=>1))` with explicit weights for every species.
If no family can be verified, pass `families=Dict()` explicitly and explain why.
An empty family table records unverified composition in the diagnostic ledger.
Charge and sites still balance. Give signed external coefficients per event in
`external` or leave the residual unknown. The latter yields `missing` in diagnostics.
External exchanges have no state equation.

Select an instance for its coverages, site residual and net uptake probability.
Select a source for a list of steps across instances and their combined `νR`.
Local species in the combined table use `(instance_id, ref)` keys.
Hosts can resolve a coefficient name with
`interface_parameter(inst, :coefficient; step_id=:loss)`. For diagnostics after a
refresh, pass the same SI values keyed by these names in `inputs`. Fixed site
geometry cannot change. A source may mix area and volume rates, so `gamma_net`
is defined only for an individual surface with a known, nonzero collision flux.

## Define a rate law

For a custom subtype of `InterfaceRate`, implement these methods in
`ChemMechSim.Interfaces`.

- `dependencies(law)` returns the species references the rate reads, including any
  species outside the reaction stoichiometry.
- `rate_basis(law)` returns `:area` for mol/m²/s or `:volume` for mol/m³/s.
- `evaluate(law, view)` returns the complete progress rate in that basis. The library
  applies the area factor once to an area rate and applies the net stoichiometry to both.

Use `view[ref]` for gas concentration or local inventory per reference volume, `surface_density(view, ref)`
for mol/m² and `coverage(view, ref)` for a fraction of sites. The view also supplies
`temperature`, `area` and `site_density`. Use `rate_parameter(view, field, value, unit)`
for a coefficient with a symbolic field name and a DynamicQuantities unit. The same law
runs on symbolic states during assembly and numerical states during diagnostics.

## Model limits

- YAML coupling supports one ideal gas with independent ideal surfaces. Bulk
  phases, nonideal surface thermodynamics and reactions between surfaces are
  outside this model. Use the Julia API for empirical uptake and inventories.
- Use a common `path_id` for overlapping descriptions of the same transfer.
  A single interface rejects duplicate paths unless they form a complete product branch set.
- A coupled solve requires `:kinetic` with the equation of state off. Use the solver's automatic
  differentiation. Requests for an analytic Jacobian or parameter VJP raise an error.
- `simulate` rejects steps below the negative of `abstol`. Use a vector in compiled state order
  for species-specific tolerances. With `build_problem`, set `negative_tolerance` separately.
- `couple(air, [])` returns a standard `ChemPhaseSystem` with the original gas solver options.

## Phase types

```@docs
ChemMechSim.Interfaces.GasPhase
ChemMechSim.Interfaces.SurfacePhase
ChemMechSim.Interfaces.Bath
ChemMechSim.Interfaces.Inventory
ChemMechSim.Interfaces.DirectHit
ChemMechSim.Interfaces.SurfaceMassAction
ChemMechSim.Interfaces.Coefficient
ChemMechSim.Interfaces.couple
ChemMechSim.Interfaces.vacancy_concentration
ChemMechSim.Interfaces.diagnostics
ChemMechSim.Interfaces.interface_parameter
```
