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

Each solver row holds mol. Use `state_index(reactor, :A; instance=:fine)`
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
- Give each instance a positive `volume` in m³ or a positive `volume_ratio`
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
  composition. Missing species in a supplied table start at zero. An empty
  table sets all amounts to zero. A gas requires positive total moles.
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

New installations use one isothermal, fixed-volume ODE system. Non-gas
reactions use mass action and `ElementaryArrhenius`. Use `ExplicitReverse`
with a second Arrhenius rate for a reversible step. A liquid needs no gas
thermodynamics. There is no transfer between instances. Joint installation
with active surfaces is unsupported. When a mechanism includes surfaces,
choose `surfaces=[]` explicitly to leave them out. Use the existing
[gas and wall interface](interfaces.md) for surface chemistry.

The new path defaults to `Rodas5P()` and `reltol=1e-8`. The default absolute
tolerance is 1e-12 mol/m³ in each local volume. Use `abstol_basis=:mol` for
raw solver tolerances. The same basis applies to `negative_tolerance`.
Trials below the negative tolerance are rejected. Supply `solver=FBDF()`
to select another integrator. For the 1 L example with `abstol=1e-13`,
FBDF at `reltol=1e-8` exceeded the relative amount balance limit of 1e-8.
The FBDF check uses `reltol=1e-10` with the same balance limit.
Gas-only calls without installation keywords
keep their original solver defaults and full concentration table requirement.
