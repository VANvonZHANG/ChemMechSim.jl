# Bulk phases

A phase defines a reaction network. An instance identifies one installation
of that network. Two instances can have different amounts and volumes.

## Define a phase without gas

Run `julia --project=. examples/demos/bulk_phases.jl` to inspect two liquids.
You can omit the gas species and reaction arrays entirely.

```julia
using ChemMechSim

aq = LiquidPhase(:aq; species=[SpeciesData(id=17, name="A", molecular_weight=0.012)])
oil = LiquidPhase(:oil; species=[SpeciesData(id=17, name="A", molecular_weight=0.024)])
m = Mechanism(; bulks=[aq, oil])
phases(m)                           # ["aq", "oil"]
species(m, :A; phase=:oil).molecular_weight  # 0.024 kg/mol
```

Use `SolidPhase` or `GenericBulkPhase` for other homogeneous regions.
All three constructors accept `reactions` and a named tuple of initial values
in `state`. Each reaction refers to species IDs in its own phase. Both the
original name and the integer ID must be unique within that phase.

Use `Mechanism(existing; bulks=[aq, oil])` to extend a loaded mechanism.
The gas retains its original species and reaction order. A phase ID must be
unique across the gas, other bulk phases, and surfaces. Without a `phase`
selector, `species` and `reactions` use the gas or the only bulk phase.
If several phases remain and none is a gas, specify `phase`.

## Check instance IDs

```julia
drops = bulk_instances(m; bulks=[
    (phase=:aq, id=:fine, amounts=Dict(:A => 1e-3)),
    (phase=:aq, id=:coarse, amounts=Dict(:A => 0.0))])
```

Each instance has its own copy of the supplied inputs. A single installation
defaults to the phase ID. Give every instance an explicit ID when repeating a
phase. `bulk_instances` resolves names before you supply reactor geometry.

## Solve a liquid reaction

Run `julia --project=. examples/demos/liquid_batch.jl` to integrate A to B
in a 1 L vial. At 100 s, A has a local concentration of about 0.27067 mol/m³.
The second calculation installs the same reaction in two disconnected drops.

```julia
a = SpeciesData(id=17, name="A")
b = SpeciesData(id=3, name="B")
rx = ReactionData(reactants=Dict(17=>1.), products=Dict(3=>1.),
                  kinetics=ElementaryArrhenius(0.02, 0., 0.))
liquid = LiquidPhase(:aq; species=[a,b], reactions=[rx])
reactor = BatchReactor(Mechanism(; bulks=[liquid]); reference_volume=1e-3,
    bulks=[(phase=:aq, id=:fine, volume=1e-5, amounts=(A=1e-3,)),
           (phase=:aq, id=:coarse, volume_ratio=0.02, amounts=(B=1e-3,))])
u0 = initial_state(reactor; temperature=298.15)
prob = build_problem(reactor, u0, (0.,100.))
sol = simulate(reactor, (0.,100.); u0)
amount(sol, :A; instance=:fine, t=100.)
concentration(sol, :A; instance=:fine, t=100.)
inventory(sol, :A; instance=:fine, t=100.)
```

Each dynamic species row holds mol. Use `state_index(reactor, :A; instance=:fine)`
to locate a row. The solver can reorder rows during compilation.
The first drop starts with 0.001 mol of A. Dividing by its own 10 mL
gives 100 mol/m³. Dividing by the 1 L reference volume gives 1 mol/m³.
Changing one drop's initial values or rate parameters leaves the other
drop's equations unchanged.

## Installation and initialization

- Omit `bulks` to install one instance of each non-gas definition. An explicit
  list selects the instances. An empty list selects none. If the mechanism
  defines a gas, its default instance uses the gas phase name. To name it,
  pass `gas=(phase=:g, id=:air, volume=1., amounts=(A=0.001,))` for a gas
  named `g`. To leave the gas out, pass `gas=nothing`.
- For a fixed box give each instance a positive `volume` in m³ or a positive `volume_ratio`
  relative to `reference_volume`. With one instance you can set `volume` on
  the reactor or let it use the reference volume. The reference defaults to
  1 m³. If the box size is implicit, `state_layout(reactor).normalized` is
  true. In that case amounts describe the normalized box.
- Supply one common positive `temperature` in K at initialization or solve
  time. You can omit it if the installed phases give one shared value.
- Each initial composition uses one table. `amounts` uses mol,
  `concentrations` uses local mol/m³ and `inventories` uses reference mol/m³.
  For `mole_fractions` or `mass_fractions`, supply `total_amount` in mol or
  `total_concentration` in local mol/m³. Mass fractions require molar masses.
  A gas can use its initial `pressure` in Pa to set the scale through the ideal
  gas law. Pressure can change as the gas reacts.
- A table passed to `initial_state`, `build_problem` or `simulate` replaces
  the instance composition. An instance table replaces the phase's `state`
  composition. Missing solutes start at zero. A dynamic solvent needs an explicit
  value, even when that value is zero. A gas requires positive total moles.
  Omitting the table at every level raises an error.
- For one instance, pass a composition keyword directly. For several,
  use `initials=(fine=(amounts=(A=2e-3,),),)` to replace just the fine drop.
  Read its resolved initial mol with `u0[:fine, :A]`. Reuse `u0` without
  resupplying temperature or composition.
- Pass `params=[(:fine, 1)=>0.04]` to change the forward Arrhenius A factor
  of reaction 1 in the fine drop for that problem. Reaction numbers are
  one-based and local to the phase. Supply the value in SI.
- Select a unique instance by `phase` or use `instance` for repeated phases.
  `volume` returns m³. `mole_fraction` and `mass_fraction` divide by the
  total within the selected instance. They require a positive denominator.

## Supported models

Bulk instances use one isothermal ODE system. Volumes are fixed unless
you choose one of the models below. A liquid needs no gas thermodynamics.
There is no transfer between instances. Joint installation
with active surfaces is unsupported. When a mechanism includes surfaces,
choose `surfaces=[]` explicitly to leave them out. Use the existing
[gas and wall interface](interfaces.md) for surface chemistry.

The new path defaults to `Rodas5P()` and `reltol=1e-8`. The default absolute
tolerance is 1e-12 mol/m³ in each initial local volume. The tolerances in mol
stay fixed throughout integration. Use `abstol_basis=:mol` for
raw solver tolerances. The same basis applies to `negative_tolerance`.
Trials below the negative tolerance are rejected. Supply `solver=FBDF()`
to select another integrator. For the 1 L example with `abstol=1e-13`,
FBDF at `reltol=1e-8` exceeded the relative amount balance limit of 1e-8.
The FBDF check uses `reltol=1e-10` with the same balance limit.
Gas-only calls without installation keywords
keep their original solver defaults and full concentration table requirement.

## Specify reversible chemistry

Run `julia --project=. examples/demos/bulk_kinetics.jl` to reproduce a
1 L batch. The forward coefficient is 0.03 s⁻¹ and the equilibrium B to A
ratio is 3. The reverse coefficient is 0.01 s⁻¹.

```julia
step = BulkReaction(reactants=Dict(17=>1.), products=Dict(3=>1.),
    kinetics=ElementaryArrhenius(0.03, 0., 0.),
    reverse_policy=EquilibriumReverse(3.; basis=:concentration))
sample = LiquidPhase(:sample; species=[a,b], reactions=[step])
network = Mechanism(; bulks=[sample])
only(bulk_rates(network, [2.,0.], 298.15)).forward  # 0.06 mol/(m³ s)
check_thermodynamic_consistency(network; mode=:error).phases[:sample].status
```

`BulkReaction` is an alias of `ReactionData`. Forward powers default to
reactant coefficients and reverse powers to product coefficients.
`ReactionMeta(orders=Dict(17=>0.5), reverse_orders=Dict(3=>2.))` changes
the powers without changing the amount balances. Each Arrhenius coefficient
uses the corresponding total order m and has units (mol/m³)^(1-m) per second.
Supply A in SI, the temperature exponent b, and Ea in J/mol.

Reactions default to `Irreversible()`. Select one reverse policy per step.

- `ExplicitReverse(ElementaryArrhenius(0.01,0.,0.))` sets an independent
  reverse law. This also works for unrelated forward and reverse orders.
- `EquilibriumReverse(value; basis=:concentration)` uses Kc directly. For
  A + B ⇌ C, use 0.1 m³/mol or `100u"L/mol"` with DynamicQuantities.
  A function such as `T -> T/100` takes T in K and must accept symbolic inputs.
- `EquilibriumReverse(100.; basis=:activity)` uses a dimensionless constant.
  Set `standard_concentration=1000.` on the liquid for activity c/1000.
  For A + B ⇌ C this gives the same Kc of 0.1 m³/mol.
- `ThermoReverse()` or `reversible=true` computes the activity constant
  from the participating species' standard Gibbs energies. Supply each
  species' `thermo` and the phase's `standard_concentration` in mol/m³.
  The ideal gas uses its own reference pressure divided by RT.

For a derived reverse law, the reverse power minus the forward power must
equal the net stoichiometric coefficient for each species. The implementation
uses kr = kf/Kc. A missing standard state or nonpositive K raises an error.

## Check reversible cycles

`check_thermodynamic_consistency(network; temperature=298.15)` compares
equilibrium constants at one temperature. For A ⇌ B, B ⇌ C and A ⇌ C,
the first two constants 2 and 3 imply 6 for the third. Each cycle records
reaction indices and signed weights in `directions`, plus `expected`,
`actual`, `log_residual` and the relative error limit. A negative weight
traverses the reaction backwards. Read `skipped` for exclusions, including
irreversible reactions and unavailable standard-state comparisons.

The default `:warn` reports a mismatch. Set `mode=:error` to reject it or
`mode=:off` to skip optional comparisons. Basic input checks always apply.
Use `BatchReactor(network; consistency=:error)` to repeat the checks for
each installation at problem construction, including any parameter overrides.
To inspect that check, pass the reactor and initial inputs to
`check_thermodynamic_consistency(reactor; temperature=298.15)`. The result
has an `instances` table. It lists reactions involving open reservoirs as
`:open_reservoir`. Results apply to the reported conditions only.

## Register a rate or a standard chemical potential

Pass a registry to the Julia constructor. Each handler takes the supplied
parameters and returns a named tuple. Declare the dependencies in argument
order. Use species IDs for local concentrations, `:T` for K and `:P` for Pa.
Provide a pure function that works with both numbers and symbolic inputs.

```julia
using DynamicQuantities
inhibition(k) = (dependencies=(3,), unit=u"s^-1", basis=:concentration,
                 derivatives=:symbolic, evaluate=cB -> k/(1+cB))
rate = BulkRate(:inhibited, 0.03; rate_type_handlers=Dict(:inhibited=>inhibition))
standard(g) = (dependencies=(:T,), unit=u"J/mol", basis=:standard,
               derivatives=:symbolic, evaluate=T -> g*T/298.15)
potential = BulkThermo(:linear, -2700.; thermo_type_handlers=Dict(:linear=>standard))
```

Pass `rate` as `kinetics` for a first-order reaction. It returns the
coefficient before applying the concentration powers. Pass `potential` as
the species' `thermo` for a standard chemical potential. This model supplies
Gibbs energy only. It accepts temperature and pressure dependencies.

## Change the volume without adding a dilution term

Run `julia --project=. examples/demos/bulk_volume.jl` to follow a water
reservoir, compress a gas and stop a shrinking drop. The reactor evaluates
concentrations as current mol divided by current m³. It multiplies the
local reaction rate by the volume once to obtain mol/s. Doubling the
volume of an inert sample therefore halves its concentration and leaves
its amount and reference inventory unchanged.

```julia
inert = Mechanism(; bulks=[LiquidPhase(:pool; species=[a])])
growing = BatchReactor(inert; volume=t -> 1e-3*(1+0.01t))
diluted = simulate(growing, (0.,100.); temperature=298.15, amounts=(A=1e-3,))
@assert isapprox(concentration(diluted,:A; t=100.),0.5)
@assert isapprox(amount(diluted,:A; t=100.),1e-3)
```

Choose one continuing volume source per instance. A function of `t` receives
seconds. A function of `(t,n)` also receives a named tuple of the local
dynamic amounts in mol. For example, `volume=(t,n) -> 1e-3 + n.B` gives a
1 L background and a contribution of 1 m³/mol of B. Functions must accept
symbolic inputs and return SI numbers. Use smooth laws within a solve.

`PartialMolarVolume` adds the background volume to the sum of each amount
times its constant partial molar volume in m³/mol. List every dynamic species
once. The background covers only untracked components and can vary with time.

```julia
model = PartialMolarVolume((A=20e-6, B=40e-6))
vial = BatchReactor(Mechanism(; bulks=[liquid]); volume=model)
reacted = simulate(vial, (0.,100.); temperature=298.15, amounts=(A=1.,))
@assert isapprox(volume(reacted; t=100.), (40-20exp(-2))*1e-6; rtol=1e-8)
```

An instance's `initial_volume` in m³ can set the scale of an initial
composition or check a volume derived from amounts. For example, with no
background, mole fractions alone require an initial volume or a total amount.
When a concentration would require solving an arbitrary state-dependent
volume law, supply `initial_volume` or start from amounts. Inconsistent
inputs raise an error. For a nonzero start time, pass `t` to `initial_state`.
`simulate` and `build_problem` use the start of the time span automatically.
Inspect `u0.volumes` and `u0.pressures` by instance ID.

## Choose how to represent a solvent

Set `solvent` on a non-gas instance. Without a solvent declaration all
listed species have dynamic amounts.

- `Implicit(:W)` leaves W out of the species list and stoichiometry.
  Use an effective rate that already accounts for the solvent. `Implicit()`
  leaves the untracked solvent unnamed.
- `Dynamic(:W)` requires W in the phase and in the initial composition.
  Reactions change its single inventory. Query it with `amount`.
- `Reservoir(:W; concentration=10.)` fixes the local concentration of W
  at 10 mol/m³. Include W in the species list and omit it from the initial
  composition. Alternatively, `Reservoir(:W; activity=0.01)` gives the same
  concentration with a phase standard concentration of 1000 mol/m³.
  `reservoir_exchange(sol; instance=:aq)` returns `rate` in mol/s and
  `cumulative` in mol. Positive values mean supply to the reacting system.
  The signed cumulative value has its own solver row outside the species
  layout. Use `concentration` for W. It has no finite amount to query.

Implicit and reservoir solvents require a positive background when using
partial molar volumes. In 1 L, 1 mmol of A at 20 mL/mol occupies 0.02 mL.
The untracked part must account for the other 999.98 mL. Implicit and
reservoir solvents disable fraction inputs and queries. With `Dynamic` or
no solvent declaration, fractions refer to the listed dynamic species only.
Background volume contributes no moles or mass to the denominator.

## Set pressure and headspace

A numeric `pressure` on a gas instance supplies the initial pressure in Pa.
For a given volume, current pressure follows the ideal gas law. Alternatively,
install `pressure=FixedPressure(8e4)` or `pressure=FixedPressure(t -> 8e4 + 20t)`
to determine the gas volume from its amount and temperature. Keep pressure
models on the instance. Initialization accepts only scalar pressure checks.

With `total_volume=0.010` on the reactor, the gas occupies the part of the
10 L vessel left by the other bulk instances. Omit the gas volume and any
prescribed gas pressure model. Liquid growth from 4 to 5 L compresses the
gas from 6 to 5 L, raising pressure by 20% at fixed temperature and gas amount.
The reference volume and thermodynamic reference pressure remain independent.

A liquid can use its own `FixedPressure` or track the named gas with
`pressure=SharedPressure(:air)`. A pressure-dependent rate requires a current
pressure model. Read the result with `pressure(sol; instance=:air, t=100.)`.

## Stop before a phase disappears

Give a shrinking instance a positive `volume_min` below its initial volume.
A downward crossing stops integration. `volume_event` reports the instance,
time, volume and reason. It returns `nothing` for ordinary completion or
termination by an unrelated callback. The solver rejects nonpositive trial
volumes and leaves all species amounts unchanged by the event.

```julia
drop = (phase=:pool, volume=t -> 1e-3*(1-0.01t), volume_min=1e-4, amounts=(A=1e-3,))
shrinking = BatchReactor(inert; bulks=[drop])
stopped = simulate(shrinking, (0.,120.); temperature=298.15)
@assert isapprox(volume_event(stopped).time,90.; rtol=1e-8)
```
