module BulkKinetics
using ChemMechSim, DynamicQuantities, OrdinaryDiffEq, Test

const T0 = 298.15
const V = 1e-3
const Vref = 4e-3
const grid = [0., 1., 10., 100., 1000.]
const K3 = EquilibriumReverse(3.; basis=:concentration)

function liquid(policy; ν=1, k=0.03, meta=ReactionMeta(), thermo=false)
    model(h) = thermo ? ConstantCp(T0, h, 0., 0., 200., 800., R_GAS) : nothing
    a = SpeciesData(id=17, name="A", elements=Dict("C"=>1), thermo=model(0.))
    b = SpeciesData(id=3, name="B", elements=Dict("C"=>ν), thermo=model(-R_GAS*T0*log(3)))
    rx = ReactionData(; reactants=Dict(17=>Float64(ν)), products=Dict(3=>1.),
                      kinetics=ElementaryArrhenius(k, 0., 0.), reverse_policy=policy, meta)
    phase = LiquidPhase(:aq; species=[a,b], reactions=[rx], standard_concentration=1000.)
    return Mechanism(; bulks=[phase])
end

function trajectory(m, initial)
    r = BatchReactor(m; volume=V, reference_volume=Vref)
    s = simulate(r, (0., last(grid)); temperature=T0, concentrations=initial, saveat=grid)
    @test isempty(state_layout(s).gas)
    @test length(first(s.u)) == length(species(m))
    @test s.retcode == ReturnCode.Success
    @test s.t == grid
    return s
end

function compare(label, quantity, actual, expected, scale, limit)
    error, i = findmax(abs.(actual .- expected) ./ scale)
    @test error <= limit
    println(label, " maximum ", (; quantity, seconds=grid[i], actual=actual[i],
                                  expected=expected[i], error, limit))
end

function check_species(label, s, name, expected, capacity)
    n = amount(s, name)
    @test all(isapprox.(concentration(s, name), n ./ V; rtol=1e-12))
    @test all(isapprox.(inventory(s, name), n ./ Vref; rtol=1e-12))
    compare(label, "aq $name mol", n, V .* expected, V*capacity, 1e-6)
    return n
end

function check_progress(label, m, s, names, ν, forward, reverse)
    rows = [state_index(s.prob.f.sys, name) for name in names]
    du = similar(first(s.u))
    observed, expected, scale = Float64[], Float64[], Float64[]
    for (u,t) in zip(s.u,s.t)
        c = u[rows] ./ V
        rf, rr = forward(c), reverse(c)
        rate = only(bulk_rates(m, c, T0))
        @test rate.forward ≈ rf rtol=1e-12
        @test rate.reverse ≈ rr rtol=1e-12
        @test abs(rate.net - (rf-rr)) <= 1e-12 * max(rf,rr)
        s.prob.f(du, u, s.prob.p, t)
        push!(observed, du[last(rows)])
        push!(expected, V*(rf-rr))
        push!(scale, V*max(rf,rr))
        for (row,coeff) in zip(rows,ν)
            @test abs(du[row] - coeff*last(expected)) <= 1e-12 * abs(coeff) * last(scale)
        end
    end
    compare(label, "aq progress mol/s", observed, expected, scale, 1e-12)
end

@testset "B3 to B5 in one litre" begin
    explicit = ExplicitReverse(ElementaryArrhenius(0.01, 0., 0.))
    reversible(t) = (1 + 3exp(-0.04t))/2
    cases = (("B3", Irreversible(), 1, 0.02, 0., t -> 2exp(-0.02t)),
             ("B4", Irreversible(), 2, 0.01, 0., t -> 2/(1 + 0.04t)),
             ("B5 explicit", explicit, 1, 0.03, 0.01, reversible),
             ("B5 concentration", K3, 1, 0.03, 0.01, reversible),
             ("B5 thermo", ThermoReverse(), 1, 0.03, 0.01, reversible))
    @testset "$label" for (label,policy,ν,k,kr,solution) in cases
        m = liquid(policy; ν, k, thermo=policy isa ThermoReverse)
        s = trajectory(m, (A=2.,))
        cA = solution.(grid)
        nA = check_species(label, s, :A, cA, 2.)
        nB = check_species(label, s, :B, (2 .- cA) ./ ν, 2/ν)
        compare(label, "aq carbon mol", nA + ν*nB, fill(2V,length(grid)), 2V, 1e-8)
        check_progress(label, m, s, (:A,:B), (-ν,1), c -> k*c[1]^ν, c -> kr*c[2])
        rate = only(bulk_rates(m, [0.5,1.5], T0))
        @test rate.kf ≈ k rtol=1e-12
        @test rate.kr ≈ kr rtol=1e-12
        if iszero(kr)
            @test rate.reverse == 0.
        else
            @test abs(rate.net) <= 1e-12 * max(rate.forward, rate.reverse)
            @test last(nB)/last(nA) ≈ 3. rtol=1e-6
        end
    end
end

function paired(policy; standard_concentration=1000.)
    a = SpeciesData(id=17, name="A", elements=Dict("Na"=>1, "E"=>-1))
    b = SpeciesData(id=3, name="B", elements=Dict("Cl"=>1, "E"=>1))
    c = SpeciesData(id=24, name="C", elements=Dict("Na"=>1, "Cl"=>1))
    rx = ReactionData(reactants=Dict(17=>1.,3=>1.), products=Dict(24=>1.),
                      kinetics=ElementaryArrhenius(0.01, 0., 0.), reverse_policy=policy)
    phase = LiquidPhase(:aq; species=[a,b,c], reactions=[rx], standard_concentration)
    return Mechanism(; bulks=[phase])
end

@testset "B5 ion pair on concentration and activity bases" begin
    lo, hi = -5 - sqrt(45.), -5 + sqrt(45.)
    q = (2-hi)/(2-lo) .* exp.(-0.01*(hi-lo) .* grid)
    cA = (hi .- lo .* q) ./ (1 .- q)
    for policy in (EquilibriumReverse(100u"L/mol"; basis=:concentration),
                   EquilibriumReverse(100.; basis=:activity))
        label = "B5 pair $(policy.basis)"
        m = paired(policy)
        @test isempty(validate(m).errors)
        rate = only(bulk_rates(m, [2., 3., 0.4], T0))
        @test rate.Kc ≈ 0.1 rtol=1e-12
        @test rate.kr ≈ 0.1 rtol=1e-12
        @test rate.net ≈ 0.02 rtol=1e-12
        s = trajectory(m, (A=2., B=2.))
        nA = check_species(label, s, :A, cA, 2.)
        nB = check_species(label, s, :B, cA, 2.)
        nC = check_species(label, s, :C, 2 .- cA, 2.)
        compare(label, "aq charge mol", nA - nB, zeros(length(grid)), 4V, 1e-8)
        for (element,n) in (("Na",nA), ("Cl",nB))
            compare(label, "aq $element mol", n + nC, fill(2V,length(grid)), 2V, 1e-8)
        end
        check_progress(label, m, s, (:A,:B,:C), (-1,-1,1), c -> 0.01*c[1]*c[2], c -> 0.1*c[3])
    end
end

@testset "B5 temperature and independent kinetic orders" begin
    for (m,expected) in ((liquid(EquilibriumReverse(T -> T/100; basis=:concentration)), T -> T/100),
                         (liquid(ThermoReverse(); thermo=true), T -> 3^(T0/T)))
        r = BatchReactor(m; volume=V)
        for T in (275., 350.)
            K = expected(T)
            @test only(bulk_rates(m, [0., 2.], T)).Kc ≈ K rtol=1e-12
            p = build_problem(r, (0.,1.); temperature=T, concentrations=(B=2.,))
            du = similar(p.u0)
            p.f(du,p.u0,p.p,0.)
            @test du[state_index(r,:A)] ≈ V*0.03*2/K rtol=1e-12
        end
    end
    meta = ReactionMeta(orders=Dict(17=>1.), reverse_orders=Dict(3=>2.))
    m = liquid(ExplicitReverse(ElementaryArrhenius(0.02, 0., 0.)); ν=2, meta)
    rate = only(bulk_rates(m, [4., 3.], T0))
    @test rate.forward ≈ 0.12 rtol=1e-12
    @test rate.reverse ≈ 0.18 rtol=1e-12
    r = BatchReactor(m; volume=V)
    p = build_problem(r, (0.,1.); temperature=T0, concentrations=(A=4., B=3.))
    du = similar(p.u0)
    p.f(du,p.u0,p.p,0.)
    @test du[state_index(r,:A)] ≈ 0.12V rtol=1e-12
    @test du[state_index(r,:B)] ≈ -0.06V rtol=1e-12
end

@testset "B5 matching catalyst orders preserve equilibrium" begin
    cat = SpeciesData(id=9, name="Z", elements=Dict("Pt"=>1))
    rx = ReactionData(reactants=Dict(17=>1.,9=>1.), products=Dict(3=>1.,9=>1.),
                      kinetics=ElementaryArrhenius(0.03, 0., 0.), reverse_policy=K3,
                      meta=ReactionMeta(orders=Dict(9=>0.5), reverse_orders=Dict(9=>0.5)))
    phase = LiquidPhase(:aq; species=[species(liquid(K3)); cat], reactions=[rx])
    m = Mechanism(; bulks=[phase])
    rate = only(bulk_rates(m, [2., 1., 4.], T0))
    @test rate.forward ≈ 0.12 rtol=1e-12
    @test rate.reverse ≈ 0.02 rtol=1e-12
    r = BatchReactor(m; volume=V)
    p = build_problem(r, (0.,1.); temperature=T0, concentrations=(A=2., B=1., Z=4.))
    du = similar(p.u0)
    p.f(du,p.u0,p.p,0.)
    @test du[state_index(r,:A)] ≈ -0.1V rtol=1e-12
    @test du[state_index(r,:Z)] == 0.
end

@testset "B5 reverse inputs" begin
    @test_throws "basis" EquilibriumReverse(3.)
    @test_throws "basis" EquilibriumReverse(3.; basis=:other)
    @test_throws r"standard[ _-]concentration" BatchReactor(
        paired(EquilibriumReverse(100.; basis=:activity); standard_concentration=nothing))
    @test_throws r"dimension|unit" BatchReactor(paired(EquilibriumReverse(1u"s"; basis=:concentration)))
    @test_throws r"dimension|unit" BatchReactor(paired(EquilibriumReverse(1u"L/mol"; basis=:activity)))
    @test_throws "thermo" BatchReactor(liquid(ThermoReverse()))
    wrong = ReactionMeta(orders=Dict(17=>2.), reverse_orders=Dict(3=>2.))
    @test_throws "order" BatchReactor(liquid(K3; meta=wrong))
    @test_throws "order" BatchReactor(liquid(ThermoReverse(); thermo=true, meta=wrong))
    @test_throws "reverse" BatchReactor(liquid(Irreversible(); meta=ReactionMeta(reverse_orders=Dict(3=>1.))))
end
end
