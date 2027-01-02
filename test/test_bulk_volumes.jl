module BulkVolumes
using ChemMechSim, DynamicQuantities, OrdinaryDiffEq, Test

const T = 298.15
const grid = [0., 1., 10., 50., 100.]
const a = SpeciesData(id=17, name="A", elements=Dict("C"=>1), molecular_weight=0.012)
const inert = Mechanism(; bulks=[LiquidPhase(:aq; species=[a])])

function network(order, k)
    b = SpeciesData(id=3, name="B", elements=Dict("C"=>order), molecular_weight=0.012*order)
    rx = BulkReaction(reactants=Dict(17=>Float64(order)), products=Dict(3=>1.),
                      kinetics=ElementaryArrhenius(k,0,0))
    return Mechanism(; bulks=[LiquidPhase(:aq; species=[a,b], reactions=[rx])])
end

function compare(quantity, times, actual, expected, scale, limit)
    error, i = findmax(abs.(actual .- expected) ./ scale)
    println(quantity, " maximum ", (; seconds=times[i], actual=actual[i], expected=expected[i],
                                    error, limit))
    @test error <= limit
end

@testset "B9 dilution and concentration leave both inventories unchanged" begin
    grow = (phase=:aq, id=:grow, volume=t -> 1e-3*(1+0.01t), amounts=(A=1e-3,))
    shrink = (phase=:aq, id=:shrink, volume=t -> 1e-3*(2-0.01t), amounts=(A=1e-3,))
    r = BatchReactor(inert; bulks=[grow,shrink], reference_volume=4e-3)
    s = simulate(r,(0.,100.); temperature=T, saveat=grid)
    @test s.retcode == ReturnCode.Success
    @test s.t == grid
    @test length(first(s.u)) == 2
    @test isnothing(volume_event(s))
    for (id,litres) in ((:grow, 1 .+ grid/100), (:shrink, 2 .- grid/100))
        @test all(isapprox.(volume(s;instance=id), litres/1000; rtol=1e-12))
        @test all(isapprox.(concentration(s,:A;instance=id), 1 ./ litres; rtol=1e-12))
        @test all(isapprox.(amount(s,:A;instance=id), 1e-3; rtol=1e-8))
        @test all(isapprox.(inventory(s,:A;instance=id), 0.25; rtol=1e-8))
    end
    @test volume(s; instance=:grow, t=37.5) ≈ 1.375e-3 rtol=1e-12
    @test concentration(s,:A; instance=:shrink, t=37.5) ≈ 1/1.625 rtol=1e-12
end

@testset "B9 starting time sets the initial scale for concentrations and tolerances" begin
    r = BatchReactor(inert; volume=t -> 1e-3*(1+0.01t))
    for t in (50.,0.)
        u = initial_state(r; t, temperature=T, concentrations=(A=2.,))
        V = (100+t)*1e-5
        @test u.volumes[:aq] ≈ V rtol=1e-12
        @test u[:aq,:A] ≈ 2V rtol=1e-12
        p = build_problem(r,(t,100.); temperature=T, concentrations=(A=2.,),
                          abstol=1e-9, negative_tolerance=1e-8)
        @test only(p.u0) ≈ 2V rtol=1e-12
        @test p.kwargs[:abstol] ≈ V*1e-9 rtol=1e-12
        invalid = p.kwargs[:isoutofdomain]
        @test !invalid([-0.9e-8*V],p.p,75.)
        @test invalid([-1.1e-8*V],p.p,75.)
    end
end

@testset "B9 second-order reaction uses the instantaneous volume" begin
    m = network(2,0.01)
    q = [1., 0.9, 0.6, 0.4, 0.25]
    times = (1.5 .* (1 ./ q .- 1) .+ 0.5 .* log.(q)) ./ 0.02
    cases = (("time", t -> 1e-3*(1+0.01t), grid, 1e-3 ./ (1 .+ 2 .* log1p.(grid/100))),
             ("state", (t,n) -> 1e-3+n.B, times, 1e-3 .* q))
    for (label,model,ts,expected) in cases
        r = BatchReactor(m; volume=model)
        s = simulate(r,(0.,last(ts)); temperature=T, amounts=(A=1e-3,), saveat=ts)
        @test s.retcode == ReturnCode.Success
        @test s.t == ts
        nA, nB = amount(s,:A), amount(s,:B)
        V = label == "time" ? (100 .+ ts) .* 1e-5 : 1e-3 .+ nB
        @test all(isapprox.(volume(s), V; rtol=1e-12))
        @test all(isapprox.(concentration(s,:A), nA ./ V; rtol=1e-12))
        compare("B9 $label A mol", ts, nA, expected, 1e-3, 1e-6)
        compare("B9 $label B mol", ts, nB, (1e-3 .- expected)/2, 5e-4, 1e-6)
        compare("B9 $label carbon mol", ts, nA + 2nB, fill(1e-3,length(ts)), 1e-3, 1e-8)
        ia, ib = state_index(r,:A), state_index(r,:B)
        progress = map(s.u,ts) do u,t
            du = similar(u)
            s.prob.f(du,u,s.prob.p,t)
            @test du[ia] == -2du[ib]
            du[ib]
        end
        rate = 0.01 .* nA.^2 ./ V
        compare("B9 $label progress mol/s", ts, progress, rate, rate, 1e-12)
    end
end

@testset "B9 reject a nonpositive trial volume and stop at the minimum" begin
    drop = (phase=:aq, id=:drop, volume=t -> 1e-3*(1-0.01t), volume_min=1e-4, amounts=(A=1e-3,))
    r = BatchReactor(inert; bulks=[drop])
    p = build_problem(r,(0.,120.); temperature=T)
    invalid = p.kwargs[:isoutofdomain]
    @test !invalid(p.u0,p.p,89.)
    @test invalid(p.u0,p.p,100.)
    @test invalid(p.u0,p.p,120.)
    s = solve(p,Rodas5P(); dt=120.)
    @test s.retcode == ReturnCode.Terminated
    @test s.stats.nreject > 0
    @test last(s.t) ≈ 90. rtol=1e-8
    @test last(volume(s)) ≈ 1e-4 rtol=1e-8
    @test all(isapprox.(amount(s,:A), 1e-3; rtol=1e-8))
    event = volume_event(s)
    @test event.instance === :drop
    @test event.reason === :volume_min
    @test event.time ≈ 90. rtol=1e-8
    @test event.volume ≈ 1e-4 rtol=1e-8
    println("B9 disappearance ", event, " rejected steps ", s.stats.nreject)
    early = ContinuousCallback((u,t,i) -> t - 89.99999999, terminate!)
    prior = simulate(r,(0.,120.); temperature=T,callback=early)
    @test prior.retcode == ReturnCode.Terminated
    @test isnothing(volume_event(prior))
    @test volume_event(s) == event
    @test_throws "volume_min" BatchReactor(inert; bulks=[merge(drop,(volume_min=0.,))])
    @test_throws "drop" initial_state(r; temperature=T, t=95.)
    @test_throws "drop" initial_state(r; temperature=T, t=110.)
end

const partials = (B=40e-6, A=20e-6)

@testset "B10 partial molar volume tracks composition and background" begin
    m = network(1,0.02)
    reacted = -expm1.(-0.02 .* grid)
    for (label,background,base) in (("complete", 0., zeros(length(grid))),
                                    ("varying", t -> 1e-5*(1+0.01t), 1e-5 .+ 1e-7 .* grid))
        r = BatchReactor(m; volume=PartialMolarVolume(partials; background))
        s = simulate(r,(0.,100.); temperature=T, amounts=(A=1.,), saveat=grid)
        @test s.retcode == ReturnCode.Success
        @test s.t == grid
        @test length(first(s.u)) == 2
        nA, nB, V = amount(s,:A), amount(s,:B), volume(s)
        compare("B10 $label A mol", grid, nA, 1 .- reacted, 1., 1e-6)
        compare("B10 $label carbon mol", grid, nA+nB, ones(length(grid)), 1., 1e-8)
        integrated = 20e-6 .+ 20e-6 .* reacted .+ base
        compare("B10 $label integrated m³", grid, V, integrated, integrated, 1e-8)
        closed = base + 20e-6 .* nA + 40e-6 .* nB
        compare("B10 $label closure m³", grid, V, closed, closed, 1e-8)
        @test all(isapprox.(concentration(s,:B), nB ./ closed; rtol=1e-12))
    end
end

@testset "B10 initial composition and untracked volume" begin
    m = network(1,0.02)
    spec = (phase=:aq, volume=PartialMolarVolume(partials), initial_volume=30e-6)
    r = BatchReactor(m; bulks=[spec])
    for input in ((mole_fractions=(A=1.,B=1.),), (concentrations=(A=1/60e-6,B=1/60e-6),))
        u = initial_state(r; temperature=T, input...)
        @test u[:aq,:A] ≈ 0.5 rtol=1e-12
        @test u[:aq,:B] ≈ 0.5 rtol=1e-12
        @test u.volumes[:aq] ≈ 30e-6 rtol=1e-12
    end
    @test_throws "aq" initial_state(r; temperature=T, concentrations=(A=1.,))
    @test_throws "aq" initial_state(r; temperature=T, amounts=(A=1.,))
    @test_throws "aq" initial_state(r; temperature=T, mole_fractions=(A=1.,), total_amount=1.)
    unscaled = BatchReactor(m; volume=PartialMolarVolume(partials))
    @test_throws "aq" initial_state(unscaled; temperature=T, mole_fractions=(A=1.,))
    @test_throws "aq" initial_state(unscaled; temperature=T, concentrations=(A=1/20e-6,))
    @test_throws "aq" BatchReactor(m; volume=PartialMolarVolume((A=20e-6,)))
    @test_throws "aq" BatchReactor(m; volume=PartialMolarVolume((A=20e-6,B=40e-6,C=1e-6)))
    for bad in (0., -1., NaN, Inf)
        @test_throws "A partial molar volume" PartialMolarVolume((A=bad,))
    end
    solute = (A=20u"mL/mol",)
    drop = (phase=:aq, solvent=Implicit(), volume=PartialMolarVolume(solute; background=999.98u"mL"))
    sample = BatchReactor(inert; bulks=[drop])
    u = initial_state(sample; temperature=T, amounts=(A=1e-3,))
    @test u.volumes[:aq] ≈ 1e-3 rtol=1e-12
    @test initial_state(sample; temperature=T, concentrations=(A=1.,))[:aq,:A] ≈ 1e-3 rtol=1e-12
    variable = PartialMolarVolume(solute; background=t -> 1e-5*(1-t))
    for mode in ((solvent=Implicit(),), (;))
        test = BatchReactor(inert; bulks=[(; phase=:aq, volume=variable, mode...)])
        p = build_problem(test,(0.,2.);temperature=T,amounts=(A=1.,))
        invalid = p.kwargs[:isoutofdomain]
        @test !invalid(p.u0,p.p,0.5)
        @test invalid(p.u0,p.p,1.) == haskey(mode,:solvent)
        @test invalid(p.u0,p.p,1.5)
        @test_throws "background" initial_state(test; temperature=T,t=1.5,amounts=(A=1.,))
    end
    @test_throws "background" BatchReactor(inert; bulks=[merge(drop,(volume=PartialMolarVolume(solute),))])
end
end
