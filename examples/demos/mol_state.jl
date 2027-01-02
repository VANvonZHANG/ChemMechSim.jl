using ChemMechSim
using OrdinaryDiffEq: DiscreteCallback, ReturnCode

m = Mechanism(
    species=[SpeciesData(id=1,name="A"), SpeciesData(id=2,name="B")],
    reactions=[ReactionData(reactants=Dict(1=>1.), products=Dict(2=>1.),
                            kinetics=ElementaryArrhenius(0.02,0.,0.))])
box = BatchReactor(m; volume=0.002, reference_volume=0.002)
u0 = initial_state(box; temperature=298.15, concentrations=Dict("A"=>50., "B"=>0.))
layout = state_layout(box)
V = layout.volume
i = state_index(extract_system(box), "A")
condition(u,t,integrator) = t == 1.0 && u[i]/V > 25
set_concentration!(integrator) = (integrator.u[i] = V*25)
cb = DiscreteCallback(condition, set_concentration!)
sol = simulate(box, (0.,2.); u0, callback=cb, tstops=[1.], reltol=1e-9, abstol=1e-12)
@assert sol.retcode == ReturnCode.Success
@assert first(sol.u)[i] == 0.1
after = findlast(==(1.), sol.t)
@assert amount(sol,:A)[after] == 0.05
@assert concentration(sol,:A)[after] == 25
println("A at 2 s = ", last(concentration(sol,:A)), " mol/m³")
