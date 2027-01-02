module BulkTrajectories
using ChemMechSim, OrdinaryDiffEq, Test

const grid = [0., 1., 10., 100., 1000.]
const long_grid = [grid; 5000.; 50000.]
const a = SpeciesData(id=17, name="A", elements=Dict("C"=>1), molecular_weight=0.012)
const oil = LiquidPhase(:oil; species=[a])

function aqueous(k; order=1, reverse_policy=Irreversible())
    b = SpeciesData(id=3, name="B", elements=Dict("C"=>order), molecular_weight=0.012*order)
    rx = ReactionData(; reactants=Dict(17=>Float64(order)), products=Dict(3=>1.0),
                      kinetics=ElementaryArrhenius(k, 0, 0), reverse_policy)
    return LiquidPhase(:aq; species=[a,b], reactions=[rx])
end

function trajectory(r, times; kwargs...)
    s = simulate(r, (0., last(times)); temperature=298.15, saveat=times, abstol=1e-13, kwargs...)
    @test s.retcode == ReturnCode.Success
    @test s.t == times
    return s
end

function compare!(worst, case, t, quantity, actual, expected, scale; limit=1e-6)
    error, i = findmax(abs.(actual .- expected) ./ scale)
    if !haskey(worst, limit) || error > worst[limit].error
        worst[limit] = (; case, quantity, seconds=t[i], expected=expected[i],
                          actual=actual[i], error, limit)
    end
    @test error <= limit
end

function report(group, worst)
    for row in values(worst)
        println(group, " maximum ", row)
    end
end

function check_species!(worst, case, s, instance, name, n, capacity, V, Vref)
    row = state_index(s.prob.f.sys, name; instance)
    raw = [u[row] for u in s.u]
    @test amount(s, name; instance) == raw
    @test volume(s; instance) == fill(V, length(s.t))
    c = concentration(s, name; instance)
    x = inventory(s, name; instance)
    @test all(isapprox.(c .* V, raw; rtol=1e-12))
    @test all(isapprox.(x .* Vref, raw; rtol=1e-12))
    if iszero(capacity)
        @test all(iszero, raw) && all(iszero, c) && all(iszero, x)
    else
        label = "$instance $name"
        compare!(worst, case, s.t, "$label mol", raw, n, capacity)
        compare!(worst, case, s.t, "$label local mol/m³", c, n ./ V, capacity/V)
        compare!(worst, case, s.t, "$label reference mol/m³", x, n ./ Vref, capacity/Vref)
    end
    return raw
end

function check_progress!(worst, case, s, instance, V, k, order)
    ia, ib = (state_index(s.prob.f.sys, name; instance) for name in (:A, :B))
    observed = map(s.u, s.t) do u, t
        du = similar(u)
        s.prob.f(du, u, s.prob.p, t)
        @test du[ia] == -order * du[ib]
        du[ib]
    end
    expected = [V * k * (u[ia]/V)^order for u in s.u]
    compare!(worst, case, s.t, "$instance progress mol/s", observed, expected, expected; limit=1e-12)
end

@testset "B3 pure liquid and B2 fixed-volume scaling" begin
    m = Mechanism(; bulks=[aqueous(0.02)])
    worst = Dict{Float64,NamedTuple}()
    Vref = 0.004
    cA = 2 .* exp.(-0.02 .* grid)
    for V in (0.001, 0.002, 1.0)
        drop = (id=:drop, phase=:aq, volume=V, concentrations=Dict(:A=>2.0))
        r = BatchReactor(m; bulks=[drop], reference_volume=Vref)
        @test isempty(state_layout(r).gas)
        for options in (V == 0.001 ? ((;), (; solver=FBDF(), reltol=1e-10)) : ((;),))
            s = trajectory(r, grid; options...)
            @test length(first(s.u)) == 2
            @test isempty(options) ? s.alg isa Rodas5P : s.alg isa FBDF
            case = "V=$V m³ $(nameof(typeof(s.alg)))"
            nA = check_species!(worst, case, s, :drop, :A, V .* cA, 2V, V, Vref)
            nB = check_species!(worst, case, s, :drop, :B, V .* (2 .- cA), 2V, V, Vref)
            compare!(worst, case, grid, "drop X_A", mole_fraction(s,:A; phase=:aq), cA ./ 2, 1.)
            compare!(worst, case, grid, "drop Y_B", mass_fraction(s,:B), 1 .- cA ./ 2, 1.)
            compare!(worst, case, grid, "drop C mol", nA+nB, fill(2V, length(grid)), 2V; limit=1e-8)
            check_progress!(worst, case, s, :drop, V, 0.02, 1)
        end
    end
    report("B2 scaling and B3", worst)
end

@testset "B2 gas, water and oil volumes and ratios" begin
    m = Mechanism(; gas_id=:g, species=[a], reactions=ReactionData[], bulks=[aqueous(0.01; order=2), oil])
    worst = Dict{Float64,NamedTuple}()
    water = 1e-9
    cA = 2 ./ (1 .+ 0.04 .* grid)
    for geometry in (:volume, :volume_ratio)
        phase(id, V, c) = (; phase=id, geometry=>V, concentrations=Dict(:A=>c))
        r = BatchReactor(m; gas=phase(:g, 1., 0.75), reference_volume=1.,
                         bulks=[phase(:aq, water, 2.), phase(:oil, 5e-10, 5.)])
        s = trajectory(r, grid)
        for (id,V,c) in ((:g,1.,0.75), (:oil,5e-10,5.))
            check_species!(worst, geometry, s, id, :A, fill(c*V, length(grid)), c*V, V, 1.)
        end
        nA = check_species!(worst, geometry, s, :aq, :A, water .* cA, 2water, water, 1.)
        nB = check_species!(worst, geometry, s, :aq, :B, water .* (2 .- cA) ./ 2, water, water, 1.)
        compare!(worst, geometry, grid, "aq C mol", nA + 2nB, fill(2water, length(grid)), 2water; limit=1e-8)
        check_progress!(worst, geometry, s, :aq, water, 0.01, 2)
    end
    report("B2 volume and ratio", worst)
end

@testset "B8 disconnected gas, two water instances and oil" begin
    inert = SpeciesData(id=4, name="Ar", elements=Dict("Ar"=>1), molecular_weight=0.039948)
    aq = aqueous(0.03; reverse_policy=ExplicitReverse(ElementaryArrhenius(0.01, 0, 0)))
    m = Mechanism(; gas_id=:g, species=[a, inert], reactions=ReactionData[], bulks=[aq, oil])
    worst = Dict{Float64,NamedTuple}()
    N = 1e-3
    steady(n) = fill(n, length(long_grid))
    for (source, gasA, fineA, coarseB) in ((:air,N,0.,0.), (:fine,0.,N,0.), (:both,0.,0.75N,0.25N))
        argon = iszero(gasA) ? N : 0.
        gas = (phase=:g, id=:air, volume=1e-3, amounts=Dict(:A=>gasA, :Ar=>argon))
        drops = [(phase=:aq, id=:fine, volume=1e-5, amounts=Dict(:A=>fineA)),
                 (phase=:aq, id=:coarse, volume=2e-5, amounts=Dict(:B=>coarseB)),
                 (phase=:oil, id=:oil, volume=5e-6, amounts=Dict(:A=>0.))]
        for permuted in (false, true)
            r = BatchReactor(m; gas, bulks=permuted ? reverse(drops) : drops, reference_volume=1e-3)
            for kfine in (source == :both ? (0.06, 0.03) : (0.03,))
                params = kfine == 0.06 ? [(:fine,1)=>0.06] : Pair[]
                s = trajectory(r, long_grid; params)
                case = "$source permuted=$permuted kfine=$kfine"
                @test length(first(s.u)) == 7
                total = check_species!(worst, case, s, :air, :A, steady(gasA), gasA, 1e-3, 1e-3)
                check_species!(worst, case, s, :air, :Ar, steady(argon), argon, 1e-3, 1e-3)
                total += check_species!(worst, case, s, :oil, :A, steady(0.), 0., 5e-6, 1e-3)
                for (id,V,n0,n,k) in ((:fine,1e-5,fineA,fineA,kfine), (:coarse,2e-5,0.,coarseB,0.03))
                    eq = n * 0.01 / (k + 0.01)
                    nA = eq .+ (n0-eq) .* exp.(-(k + 0.01) .* long_grid)
                    left = check_species!(worst, case, s, id, :A, nA, n, V, 1e-3)
                    right = check_species!(worst, case, s, id, :B, n .- nA, n, V, 1e-3)
                    total += left + right
                    iszero(n) || compare!(worst, case, long_grid, "$id C mol", left+right, steady(n), n; limit=1e-8)
                end
                compare!(worst, case, long_grid, "total C mol", total, steady(N), N; limit=1e-8)
            end
        end
    end
    report("B8 disconnected", worst)
end
end
