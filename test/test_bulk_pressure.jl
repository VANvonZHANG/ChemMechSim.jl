module BulkPressure
using ChemMechSim, DynamicQuantities, OrdinaryDiffEq, Test

const T = 298.15
const P0 = 8e4
const V0 = 6e-3
const n0 = P0*V0/(R_GAS*T)
const grid = [0., 1., 10., 50., 100.]
const span = (0., last(grid))
const argon = SpeciesData(id=17, name="Ar", elements=Dict("Ar"=>1))
const air = (phase=:g, id=:air, amounts=(Ar=n0,), pressure=P0)
const liquid = (phase=:aq, id=:drop, volume=t -> 4e-3 + 1e-5*t, amounts=(A=1e-3,))

function compare(quantity, actual, expected, scale, limit)
    error, i = findmax(abs.(actual .- expected) ./ scale)
    @test error <= limit
    println("B9 maximum ", (; quantity, seconds=grid[i], actual=actual[i],
                             expected=expected[i], error, limit))
end

@testset "B9 gas headspace and local pressure-dependent chemistry" begin
    handlers = Dict(:linear => p -> (dependencies=(:P,), unit=u"s^-1",
        basis=:concentration, derivatives=:symbolic, evaluate=P -> 0.01*P/p))
    rx = BulkReaction(reactants=Dict(17=>1.), products=Dict(3=>1.),
                      kinetics=BulkRate(:linear, P0; rate_type_handlers=handlers))
    species_aq = [SpeciesData(id=i, name=name, elements=Dict("C"=>1))
                  for (i,name) in ((17,"A"),(3,"B"))]
    aq = LiquidPhase(:aq; species=species_aq, reactions=[rx])
    m = Mechanism(; gas_id=:g, species=[argon], reactions=ReactionData[],
                  reference_pressure=97500., bulks=[aq])
    gas_volume = V0 .* (1 .- grid ./ 600)
    gas_pressure = P0 .* V0 ./ gas_volume
    for (label, model, expected_P, fraction) in (
            ("shared", SharedPressure(:air), gas_pressure, (1 .- grid ./ 600).^6),
            ("independent", FixedPressure(120u"kPa"), fill(1.5P0,length(grid)), exp.(-0.015 .* grid)))
        drop = merge(liquid, (pressure=model,))
        r = BatchReactor(m; gas=air, bulks=[drop], total_volume=10u"L", reference_volume=2e-3)
        u0 = initial_state(r; temperature=T)
        @test u0.pressures[:air] ≈ P0 rtol=1e-12
        @test u0.pressures[:drop] ≈ first(expected_P) rtol=1e-12
        s = simulate(r, span; u0, saveat=grid)
        @test s.retcode == ReturnCode.Success
        @test s.t == grid
        @test length(first(s.u)) == 3
        compare("$label air Ar mol", amount(s,:Ar; instance=:air), fill(n0,length(grid)), n0, 1e-8)
        @test all(isapprox.(volume(s; instance=:air), gas_volume; rtol=1e-12))
        @test all(isapprox.(volume(s; instance=:drop) .+ gas_volume, 0.010; rtol=1e-12))
        compare("$label air Pa", pressure(s; instance=:air), gas_pressure, gas_pressure, 1e-12)
        compare("$label drop Pa", pressure(s; phase=:aq), expected_P, expected_P, 1e-12)
        @test pressure(s; instance=:air, t=100.)/P0 ≈ 1.2 rtol=1e-12
        @test u0.pressures[:air] ≈ P0 rtol=1e-12
        @test m.reference_pressure == 97500.
        a, b = (amount(s,name; instance=:drop) for name in (:A,:B))
        compare("$label drop A mol", a, 1e-3 .* fraction, 1e-3, 1e-6)
        compare("$label drop B mol", b, 1e-3 .* (1 .- fraction), 1e-3, 1e-6)
        compare("$label drop carbon mol", a+b, fill(1e-3,length(grid)), 1e-3, 1e-8)
        inert = state_index(r,:Ar; instance=:air)
        row = state_index(r,:B; instance=:drop)
        rates = map(s.u, s.t) do u, t
            du = similar(u)
            s.prob.f(du,u,s.prob.p,t)
            @test iszero(du[inert])
            du[row]
        end
        expected_rates = 0.01 .* expected_P ./ P0 .* a
        compare("$label drop progress mol/s", rates, expected_rates, expected_rates, 1e-12)
    end
end

@testset "B9 initial gas pressure and prescribed pressure" begin
    a = SpeciesData(id=17, name="A", elements=Dict("C"=>2))
    b = SpeciesData(id=3, name="B", elements=Dict("C"=>1))
    rx = BulkReaction(reactants=Dict(17=>1.), products=Dict(3=>2.),
                      kinetics=ElementaryArrhenius(0.02,0.,0.))
    m = Mechanism(; gas_id=:g, species=[a,b], reactions=[rx])
    f = exp.(-0.02 .* grid)
    growth = 2 .- f
    prescribed = P0 .* (1 .+ 0.01 .* grid)
    for (label, inputs, expected_P, expected_V) in (
            ("initial", (pressure=P0, volume=V0, amounts=(A=n0,)), P0 .* growth, fill(V0,length(grid))),
            ("fixed", (pressure=FixedPressure(P0), initial_volume=V0, mole_fractions=(A=1.,)),
                fill(P0,length(grid)), V0 .* growth),
            ("time", (pressure=FixedPressure(t -> P0*(1+0.01t)), amounts=(A=n0,)),
                prescribed, V0 .* growth .* P0 ./ prescribed))
        r = BatchReactor(m; gas=(; phase=:g, id=:air, inputs...))
        s = simulate(r, span; temperature=T, saveat=grid)
        @test s.retcode == ReturnCode.Success
        @test s.t == grid
        compare("$label air Pa", pressure(s), expected_P, P0, 1e-6)
        compare("$label air m³", volume(s), expected_V, V0, 1e-6)
        na, nb = amount(s,:A), amount(s,:B)
        compare("$label air A mol", na, n0 .* f, n0, 1e-6)
        compare("$label air carbon mol", 2na+nb, fill(2n0,length(grid)), 2n0, 1e-8)
        @test all(isapprox.(pressure(s) .* volume(s), (na+nb) .* (R_GAS*T); rtol=1e-12))
        @test all(isapprox.(concentration(s,:A), na ./ volume(s); rtol=1e-12))
    end
end

@testset "B9 pressure and geometry constraints" begin
    aq = LiquidPhase(:aq; species=[SpeciesData(id=17, name="A")])
    m = Mechanism(; gas_id=:g, species=[argon], reactions=ReactionData[], bulks=[aq])
    @test_throws r"gas|total_volume" BatchReactor(m; gas=nothing, bulks=[liquid], total_volume=0.01)
    for conflict in ((volume=V0,), (volume_ratio=0.5,), (pressure=FixedPressure(P0),))
        @test_throws r"volume|pressure" BatchReactor(m; gas=merge(air,conflict),
                                                  bulks=[liquid], total_volume=0.01)
    end
    @test_throws r"volume|pressure" BatchReactor(m; bulks=[],
        gas=(phase=:g, volume=V0, pressure=FixedPressure(P0), amounts=(Ar=n0,)))
    @test_throws r"air|pressure" initial_state(BatchReactor(m; gas=merge(air,(pressure=P0/2,)),
        bulks=[liquid], total_volume=0.01); temperature=T)
    @test_throws r"air|volume" initial_state(BatchReactor(m; gas=air, bulks=[liquid],
        total_volume=4e-3); temperature=T)
    shared = BatchReactor(m; gas=air, total_volume=0.01,
        bulks=[merge(liquid,(pressure=SharedPressure(:air),))])
    independent = BatchReactor(m; gas=air, total_volume=0.01,
        bulks=[merge(liquid,(pressure=FixedPressure(1.5P0),))])
    @test_throws "shared pressure" build_problem(shared,span; u0=initial_state(independent;temperature=T))
    for model in (SharedPressure(:air),FixedPressure(P0))
        @test_throws "pressure model" initial_state(shared; temperature=T, initials=(drop=(pressure=model,),))
    end
    fixed = (phase=:g, id=:air, pressure=FixedPressure(P0))
    for conflict in ((initial_volume=V0/2, amounts=(Ar=n0,)), (mole_fractions=(Ar=1.,),))
        @test_throws r"air|volume" initial_state(BatchReactor(m; bulks=[],
            gas=merge(fixed,conflict)); temperature=T)
    end
    for source in (:drop, :missing)
        @test_throws r"gas|pressure|source" BatchReactor(m; gas=air, total_volume=0.01,
            bulks=[merge(liquid,(pressure=SharedPressure(source),))])
    end
    for bad in (0., -1., NaN, Inf)
        @test_throws "pressure" FixedPressure(bad)
    end
    @test_throws "pressure" initial_state(BatchReactor(m; bulks=[],
        gas=merge(air, (pressure=FixedPressure(t -> P0*t),))); temperature=T)
end
end
