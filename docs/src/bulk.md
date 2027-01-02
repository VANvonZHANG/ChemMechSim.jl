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
