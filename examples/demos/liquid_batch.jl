using ChemMechSim

a = SpeciesData(id=17, name="A", elements=Dict("C"=>1))
b = SpeciesData(id=3, name="B", elements=Dict("C"=>1))
convert_ab = ReactionData(reactants=Dict(17=>1.0), products=Dict(3=>1.0),
                          kinetics=ElementaryArrhenius(0.02, 0, 0))
aq = LiquidPhase(:aq; species=[a,b], reactions=[convert_ab])
mech = Mechanism(; bulks=[aq])

vial = BatchReactor(mech; volume=1e-3)
sol = simulate(vial, (0.,1000.); temperature=298.15, concentrations=(A=2.,),
               saveat=[0.,1.,10.,100.,1000.])
for (t, c, n) in zip(sol.t, concentration(sol,:A), amount(sol,:B))
    println("At $t s, A = $c mol/m³ and B = $n mol")
end
@assert maximum(abs, concentration(sol,:A) - 2 .* exp.(-0.02 .* sol.t)) < 2e-6

drops = BatchReactor(mech; reference_volume=1e-3, bulks=[
    (phase=:aq, id=:fine,   volume=1e-5, amounts=(A=1e-3,)),
    (phase=:aq, id=:coarse, volume=2e-5, amounts=(B=1e-3,))])
u0 = initial_state(drops; temperature=298.15)
solution = simulate(drops, (0.,100.); u0)
for instance in (:fine, :coarse)
    n = amount(solution,:A; instance, t=100.)
    c = concentration(solution,:A; instance, t=100.)
    x = inventory(solution,:A; instance, t=100.)
    println("$instance at 100 s has $n mol of A, $c mol/m³ locally and $x mol/m³ of reference volume")
end
@assert all(iszero, amount(solution,:A; instance=:coarse))
@assert isapprox(amount(solution,:A; instance=:fine, t=100.), 1e-3 * exp(-2); rtol=1e-6)
