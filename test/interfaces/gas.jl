module InterfaceGasTests

using Test
using ChemMechSim
using ChemMechSim.Interfaces
using ForwardDiff
using ModelingToolkit: getname, parameters, unknowns

include(joinpath(@__DIR__, "..", "..", "examples", "atmospheric", "tools", "mcm_rate_types.jl"))

struct DefaultCollider <: AbstractKinetics end
ChemMechSim.needs_T(::DefaultCollider) = false

function ChemMechSim.symbolic_rate(::DefaultCollider, rx::ReactionData, ctx::ChemMechSim.RateCtx)
    M = ChemMechSim._meff(ctx, Dict{SpeciesID,Float64}())
    k = rate_param(Symbol("k_", ctx.j, "_A"), 0.75, ChemMechSim._k_unit(ctx.order + 1, 0))
    return k * M * ChemMechSim._mass_action(rx.reactants, ctx.cvar)
end

gas_species(names) = [SpeciesData(id=10i, name=name, molecular_weight=0.028,
                                 elements=Dict("N" => 2)) for (i, name) in enumerate(names)]

function wall_for(air; adsorption=false)
    A = Gas(air, :A)
    material = SurfacePhase(:solid, site_density=0.5)
    As = Adsorbate(material, :A, composition_of=A)
    v = Vacancy(material)
    steps = [InterfaceReaction(:off, [As=>1], [A=>1, v=>1], Desorption(2.0))]
    if adsorption
        push!(steps, InterfaceReaction(:on, [A=>1, v=>1], [As=>1], Sticking(A, 0.01)))
    end
    chem = Interface(:exchange, adjacent=(air,), surface=material, reactions=steps)
    return InterfaceInstance(:wall, chem, area_per_volume=0.4), As, v
end

function rhs(prob, u=prob.u0)
    du = similar(u)
    prob.f(du, u, prob.p, 0.0)
    return du
end

@testset "C0 and C7. Only gas concentrations enter the three collider sums" begin
    species = gas_species(["A", "B", "C", "D"])
    third = ThirdBodyArrhenius(ElementaryArrhenius(2, 0, 0), Dict(20=>3.0))
    falloff = LindemannFalloff(ElementaryArrhenius(3, 0, 0), ElementaryArrhenius(5, 0, 0),
                               Dict(40=>0.5))
    reactions = [ReactionData(reactants=Dict(10=>1.0), products=Dict(id=>1.0), kinetics=k)
                 for (id, k) in zip((20, 30, 40), (third, falloff, DefaultCollider()))]
    mech = Mechanism(species=species, reactions=reactions)
    original_rows = copy(reactions)
    air = GasPhase(:air, mech)
    gas = Dict("A"=>0.8, "B"=>0.3, "C"=>0.2, "D"=>0.5)
    span = (0.0, 1.0)
    pure = ChemPhaseSystem(mech; checks=true)
    empty_model = couple(air, []; checks=true)
    @test empty_model isa ChemPhaseSystem
    for symbols in (unknowns, parameters)
        @test getname.(symbols(extract_system(pure))) == getname.(symbols(extract_system(empty_model)))
    end
    base = build_problem(pure, gas, span)
    empty_prob = build_problem(empty_model, gas, span)
    @test rhs(empty_prob) == rhs(base)
    @test get(empty_prob.kwargs, :callback, nothing) === get(base.kwargs, :callback, nothing)

    wall, As, v = wall_for(air; adsorption=true)
    model = couple(air, [wall]; checks=true)
    sys = extract_system(model)
    products = ["B", "C", "D"]
    rows = state_index.(Ref(sys), products)
    M = sum(values(gas))
    Pr = 3 * (M - 0.5 * gas["D"]) / 5
    expected = gas["A"] .* [2 * (M + 2 * gas["B"]), 5 * Pr / (1 + Pr), 0.75 * M]
    base_rows = state_index.(Ref(extract_system(pure)), products)
    @test all(isapprox.(rhs(base)[base_rows], expected; rtol=1e-12))
    for θ in (0.2, 0.8)
        u0 = initial_state(model, gas; coverages=Dict(:wall=>Dict(As=>θ)))
        prob = build_problem(model, u0, span; temperature=300.0)
        @test prob.u0[state_index(model, :wall, As)] ≈ 0.2 * θ rtol=1e-12
        @test all(isapprox.(rhs(prob)[rows], expected; rtol=1e-12))
        J = ForwardDiff.jacobian(u -> rhs(prob, u), prob.u0)
        iv, ia = state_index(model, :wall, v), state_index(model, :wall, As)
        @test all(iszero, J[rows, [iv, ia]])
        @test J[ia, state_index(sys, "A")] > 0
        @test J[ia, iv] > 0
        @test J[ia, ia] ≈ -2.0 rtol=1e-12
        for j in eachindex(prob.u0)
            h = zeros(length(prob.u0))
            h[j] = 1e-6
            fd = (rhs(prob, prob.u0 + h) - rhs(prob, prob.u0 - h)) / (2 * h[j])
            @test all(isapprox.(J[:, j], fd; rtol=1e-5))
        end
    end
    @test [s.id for s in mech.species] == [10, 20, 30, 40]
    @test mech.reactions == original_rows
    @test all(rx -> rx.reactants == Dict(10=>1.0), mech.reactions)
    @test [rx.products for rx in mech.reactions] == [Dict(id=>1.0) for id in (20, 30, 40)]
    @test third.efficiencies == Dict(20=>3.0)
    @test falloff.efficiencies == Dict(40=>0.5)
end

@testset "C7b. Photolysis keeps its row and only the reverse rate needs T" begin
    species = gas_species(["A", "B", "C"])
    reverse = ExplicitReverse(ElementaryArrhenius(3, 0, 400 * R_GAS))
    reversible = ReactionData(reactants=Dict(10=>1.0), products=Dict(20=>1.0),
                              kinetics=ElementaryArrhenius(2, 0, 0), reverse_policy=reverse)
    photo = ReactionData(reactants=Dict(20=>1.0), products=Dict(30=>1.0),
                         kinetics=ZenithPhotolysis(0.2, 1.0, 0.0, 0.2))
    mech = Mechanism(species=species, reactions=[reversible, photo])
    air = GasPhase(:air, mech)
    wall, As, _ = wall_for(air)
    model = couple(air, [wall]; checks=true)
    sys = extract_system(model)
    @test findall(rx -> rx.kinetics isa ZenithPhotolysis, mech.reactions) == [2]
    J = only(p for p in parameters(sys) if getname(p) == :k_2_A)
    gas = Dict("A"=>0.8, "B"=>0.7, "C"=>0.1)
    u0 = initial_state(model, gas; coverages=Dict(:wall=>Dict(As=>0.5)))
    for T in (250.0, 500.0), light in (0.0, 0.1)
        prob = build_problem(model, u0, (0.0, 1.0); temperature=T, params=[J=>light])
        du = rhs(prob)
        net = 2 * gas["A"] - 3 * exp(-400 / T) * gas["B"]
        @test du[state_index(sys, "A")] ≈ -net + 2 * 0.1 rtol=1e-12
        @test du[state_index(sys, "B")] ≈ net - light * gas["B"] rtol=1e-12
        @test du[state_index(sys, "C")] ≈ light * gas["B"] rtol=1e-12
    end

    plog = PlogRate([ChemMechSim.PlogPoint(1e4, 1e3, 0, 0), ChemMechSim.PlogPoint(1e6, 1e2, 0, 0)])
    pressure = ReactionData(reactants=Dict(10=>1.0), products=Dict(20=>1.0), kinetics=plog)
    pressurized = GasPhase(:air, Mechanism(species=species, reactions=[pressure]))
    pressure_wall, _, _ = wall_for(pressurized)
    @test_throws ArgumentError couple(pressurized, [pressure_wall]; checks=true)
end

end
