using ChemMechSim

a = SpeciesData(id=17, name="A", elements=Dict("C"=>1))
w = SpeciesData(id=9, name="W", elements=Dict("H"=>2, "O"=>1))
b = SpeciesData(id=3, name="B", elements=Dict("C"=>1, "H"=>2, "O"=>1))
hydration = BulkReaction(reactants=Dict(17=>1., 9=>1.), products=Dict(3=>1.),
                         kinetics=ElementaryArrhenius(0.01, 0., 0.))
aq = LiquidPhase(:aq; species=[a,w,b], reactions=[hydration])
water = Mechanism(; bulks=[aq])
sample = (phase=:aq, solvent=Reservoir(:W; concentration=10.), amounts=(A=1e-3,),
          volume=PartialMolarVolume((A=20e-6, B=40e-6); background=999.98e-6))
vial = BatchReactor(water; bulks=[sample])
wet = simulate(vial, (0.,100.); temperature=298.15)
for t in (0.,10.,100.)
    supplied = reservoir_exchange(wet; t).cumulative
    product = amount(wet,:B; t)
    @assert abs(supplied - product) <= 1e-11
    @assert abs(product + 1e-3*expm1(-0.1t)) <= 1e-9
    @assert isapprox(volume(wet; t), 1e-3 + 20e-6*product; rtol=1e-8)
    println("At $t s the water supply is $supplied mol and the volume is $(volume(wet; t)) m³")
end

argon = SpeciesData(id=1, name="Ar", elements=Dict("Ar"=>1))
inert = LiquidPhase(:liquid; species=[a])
mixture = Mechanism(; gas_id=:g, species=[argon], reactions=ReactionData[], bulks=[inert])
air = (phase=:g, id=:air, pressure=8e4, mole_fractions=(Ar=1.,))
pool = (phase=:liquid, volume=t -> 4e-3 + 1e-5*t, pressure=SharedPressure(:air), amounts=(A=1e-3,))
vessel = BatchReactor(mixture; gas=air, bulks=[pool], total_volume=0.010)
s = simulate(vessel, (0.,100.); temperature=298.15)
p = pressure(s; instance=:air, t=100.)
@assert isapprox(p, 96000.; rtol=1e-12)
@assert pressure(s; instance=:liquid, t=100.) == p
@assert isapprox(concentration(s,:A; t=100.), 0.2; rtol=1e-12)
println("The 5 L gas space ends at $p Pa")

drop = (phase=:liquid, volume=t -> 1e-3*(1-0.01t), volume_min=1e-4, amounts=(A=1e-3,))
drying = BatchReactor(mixture; gas=nothing, bulks=[drop])
stopped = simulate(drying, (0.,120.); temperature=298.15)
event = volume_event(stopped)
@assert event.instance === :liquid && event.reason === :volume_min
@assert isapprox(event.time,90.; rtol=1e-8)
@show event
