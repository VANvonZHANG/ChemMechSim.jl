using ChemMechSim

water = LiquidPhase(:aq; species=[SpeciesData(id=7, name="A", molecular_weight=0.012)])
oil = LiquidPhase(:oil; species=[SpeciesData(id=2, name="A", molecular_weight=0.024)])
mech = Mechanism(; bulks=[water, oil])
for phase in phases(mech)
    println(phase, " A = ", species(mech, :A; phase).molecular_weight, " kg/mol")
end

drops = bulk_instances(mech; bulks=[
    (phase=:aq, id=:fine, amounts=Dict(:A => 1e-3)),
    (phase=:aq, id=:coarse, amounts=Dict(:A => 0.0))])
for drop in drops
    println(drop.id, " starts with ", drop.state.amounts[:A], " mol")
end
