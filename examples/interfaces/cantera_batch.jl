using ChemMechSim

data = joinpath(@__DIR__, "..", "..", "test", "m7", "data")
mech = load_mechanism(joinpath(data, "ptcombust.yaml"))
reactor = BatchReactor(mech;
    surfaces=[(phase="Pt_surf", area_per_volume=100.0)], energy=:adiabatic)
sol = simulate(reactor, (0.0, 1.0); temperature=900.0, pressure=101325.0)
@assert last(sol.t) == 1.0
iT = state_index(extract_system(reactor), "T")
println("Final gas temperature (K): ", last(sol.u)[iT])
println("Site fractions: ", surface_coverages(reactor, :Pt_surf, last(sol.u)))
