using ChemMechSim
using ChemMechSim.Interfaces
using OrdinaryDiffEq: Rodas5P
using SciMLBase: successful_retcode

function hydrogen_wall()
    gas = load_mechanism(joinpath(@__DIR__, "..", "mechanism", "h2o2.yaml"))
    air = GasPhase(:air, gas)
    H = Gas(air, :H)
    solid = SurfacePhase(:solid, site_density=2.7063e-5)
    Hs = Adsorbate(solid, :H, composition_of=H)
    v = Vacancy(solid)
    exchange = Interface(:hydrogen, adjacent=(air,), surface=solid, reactions=[
        InterfaceReaction(:adsorb, [H=>1, v=>1], [Hs=>1], Sticking(H, 0.2)),
        InterfaceReaction(:desorb, [Hs=>1], [H=>1, v=>1], Desorption(10.0))
    ])
    wall = InterfaceInstance(:wall, exchange, area_per_volume=1.0)
    model = couple(air, [wall]; checks=true)
    gas_u0 = Dict(sp.name => 0.0 for sp in gas.species)
    merge!(gas_u0, Dict("H"=>2.7e-5, "H2"=>0.1, "O2"=>0.05, "AR"=>13.4))
    u0 = initial_state(model, gas_u0)
    temperature = 900.0
    sol = simulate(model, (0.0, 1e-4); u0, temperature, solver=Rodas5P(),
                   reltol=1e-9, abstol=1e-18, saveat=1e-5)
    successful_retcode(sol) || error("Solve failed with $(sol.retcode)")
    d = diagnostics(model, sol.u[end], sol.t[end]; temperature, instance_id=:wall, gas=H)
    return (; gas, model, sol, Hs, v, diagnostics=d)
end

if abspath(PROGRAM_FILE) == @__FILE__
    result = hydrogen_wall()
    println("Final H coverage = ", result.diagnostics.coverages[result.Hs])
    println("Site residual (mol/m³) = ", result.diagnostics.site_residual)
end
