using ChemMechSim

data = joinpath(@__DIR__, "..", "..", "test", "m7", "data")
mech = load_mechanism(joinpath.(data, ["air.yaml", "carbon.yaml", "oxide.yaml"])...)
reactor = BatchReactor(mech; surfaces=[
    (id=:fine, phase="carbon", radius=5e-8, number_density=5e13),
    (id=:coarse, phase="carbon", radius=5e-7, number_density=5e11),
    (id=:mineral, phase="oxide", area_per_volume=2.0)
])
sol = simulate(reactor, (0.0, 10.0); coverages=Dict(
    :fine => Dict("V"=>0.8, "O3X"=>0.2),
    :coarse => Dict("V"=>0.6, "O3X"=>0.25, "OX"=>0.15),
    :mineral => Dict("V"=>0.7, "O3X"=>0.1, "OX"=>0.2)))
@assert last(sol.t) == 10.0
i = state_index(extract_system(reactor), "O3")
println("Ozone (mol/m³): ", first(sol.u)[i], " -> ", last(sol.u)[i])
for id in (:fine, :coarse, :mineral)
    println(id, " site fractions: ", surface_coverages(reactor, id, last(sol.u)))
end
