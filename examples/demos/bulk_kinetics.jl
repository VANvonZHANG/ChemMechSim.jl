using ChemMechSim

a = SpeciesData(id=17, name="A", elements=Dict("C"=>1))
b = SpeciesData(id=3, name="B", elements=Dict("C"=>1))
rx = BulkReaction(reactants=Dict(17=>1.), products=Dict(3=>1.),
    kinetics=ElementaryArrhenius(0.03, 0., 0.),
    reverse_policy=EquilibriumReverse(3.; basis=:concentration))
aq = LiquidPhase(:aq; species=[a,b], reactions=[rx])
m = Mechanism(; bulks=[aq])
report = check_thermodynamic_consistency(m; mode=:error)
@show report.phases[:aq].status
rate = only(bulk_rates(m, [2.,0.], 298.15))
@assert isapprox(rate.kr, 0.01; rtol=1e-12)
@show rate

reactor = BatchReactor(m; volume=1e-3, consistency=:error)
sol = simulate(reactor, (0.,1000.); temperature=298.15, concentrations=(A=2.,),
               saveat=[0.,1.,10.,100.,1000.])
for (t,ca,nb) in zip(sol.t, concentration(sol,:A), amount(sol,:B))
    @assert abs(ca - (1+3exp(-0.04t))/2) <= 2e-6
    @assert abs(ca*1e-3 + nb - 2e-3) <= 2e-11
    println("At $t s A has concentration $ca mol/m³ and B has amount $nb mol")
end
