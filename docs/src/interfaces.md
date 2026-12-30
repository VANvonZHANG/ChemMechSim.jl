# Gas and wall chemistry

Use `ChemMechSim.Interfaces` to add reversible adsorption or one-way capture to a gas mechanism.
Each wall or particle population owns its inventory. All instances exchange material with the same gas
in one isothermal solve. The original gas species alone contribute to third-body concentrations.

## Add a wall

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
to print the coverage and the site residual. Pass the same temperature in kelvin to the solve and
to `diagnostics`. The diagnostic steps include the area flux `j`, volume rate `R`, and signed
source terms `νR` for reactions that consume or release the selected gas. Net desorption gives
a negative `gamma_net`. Zero area, zero gas concentration, or an unspecified molecular weight
makes this ratio `missing`.

## Specify the initial inventory

Give one gas concentration in mol/m³ for every species. For each instance, give the initial
fraction of sites occupied by each adsorbate. Unspecified adsorbates start empty.
An adsorbate with `sites=2` at coverage 0.6 starts with 0.3 times the site capacity in mol/m³.
The solver evolves vacancies independently after filling the remaining sites at initialization.

Set `area_per_volume` in m⁻¹ and `site_density` in mol/m². Their product gives the fixed
capacity in mol/m³. Use `state_index(model, :wall, Hs)` for the adsorbed concentration and
`state_index(extract_system(model), "H")` for the gas concentration in a solution vector.

To hold a reactant concentration constant, create
`feed = Bath(:feed, composition_of=H, concentration=2.7e-5)`. Declare
`adjacent=(air, feed)` and replace `H` with `feed` in the wall steps and sticking law.
The bath contributes to `step.exchange` and has no differential equation.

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

## Define a rate law

For a custom subtype of `InterfaceRate`, implement these methods in
`ChemMechSim.Interfaces`.

- `dependencies(law)` returns the species references the rate reads, including any
  species outside the reaction stoichiometry.
- `rate_basis(law)` returns `:area` for mol/m²/s or `:volume` for mol/m³/s.
- `evaluate(law, view)` returns the complete progress rate in that basis. The library
  applies the area factor once to an area rate and applies the net stoichiometry to both.

Use `view[ref]` for concentration per reference volume, `surface_density(view, ref)`
for mol/m² and `coverage(view, ref)` for a fraction of sites. The view also supplies
`temperature`, `area` and `site_density`. Use `rate_parameter(view, field, value, unit)`
for a coefficient with a symbolic field name and a DynamicQuantities unit. The same law
runs on symbolic states during assembly and numerical states during diagnostics.

## Model limits

- Declare surface steps in Julia. The gas YAML loader keeps its original phase selection.
- Each step must conserve elements, charge, and sites. Use a common `path_id` for mutually
  exclusive descriptions of the same transfer. A single interface rejects duplicate paths.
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
```
