module InterfaceOwnershipTests

using Test
using ChemMechSim
using ChemMechSim.Interfaces
using DynamicQuantities: @u_str
using ModelingToolkit: getname, parameters

const T = 298.0
const mass = 8 * 8.31446261815324 * T / (π * 400^2)
const species = [SpeciesData(id=i, name=s, molecular_weight=mass, elements=Dict("X"=>1))
                 for (i,s) in ((10,"A"), (20,"B"))]
const air = GasPhase(:gas, Mechanism(; species, reactions=ReactionData[]))
const A, B = Gas(air, :A), Gas(air, :B)
const X = Inventory(:X, composition_of=A)
const X2 = Inventory(:X2, elements=Dict("X"=>2))

function initial(model; a=1.0, b=0.0)
    u0 = initial_state(model, Dict("A"=>a, "B"=>b))
    prob = build_problem(model, u0, (0.0, 1.0); temperature=T)
    du = similar(prob.u0)
    prob.f(du, prob.u0, prob.p, 0.0)
    return prob.u0, du
end

@testset "C2. One probability, two products and one gas film" begin
    function channel(id, weight, m, product; gamma=0.01)
        InterfaceReaction(id, [A=>m], [product=>1], Uptake(A, LocalGamma(gamma));
                          path_id=:capture, branch_weight=weight, source_id=:total)
    end
    single = channel(:single, 0.5, 1, X)
    pair = channel(:pair, 0.5, 2, X2)
    branches(rs...) = Interface(:capture, adjacent=(air,), reactions=collect(rs))
    chem = branches(single, pair)
    dust = InterfaceInstance(:dust, chem; area_per_volume=0.01, film=GasFilm(1))
    wall = InterfaceInstance(:wall, chem; area_per_volume=0.02, film=GasFilm(1))
    model = couple(air, [dust, wall]; checks=true)
    u, du = initial(model)
    d = diagnostics(model, u, 0.0; source_id=:total, gas=A, temperature=T)
    @test d.instances[:dust].net ≈ 0.005 rtol=1e-12
    @test d.instances[:wall].net ≈ 0.010 rtol=1e-12
    @test d.net ≈ 0.015 rtol=1e-12
    @test du[state_index(model.sys, "A")] ≈ -d.net rtol=1e-12
    @test du[state_index(model, :dust, X)] ≈ 0.0025 rtol=1e-12
    @test du[state_index(model, :dust, X2)] ≈ 0.00125 rtol=1e-12
    @test d.νR[(:wall,X2)] ≈ 0.0025 rtol=1e-12
    @test all(s -> isapprox(s.k, s.instance_id === :dust ? 0.0025 : 0.005; rtol=1e-12), d.steps)
    @test_throws ArgumentError branches(single)
    @test_throws ArgumentError branches(single, channel(:pair, 0.6, 2, X2))
    @test_throws ArgumentError branches(single, channel(:pair, 0.5, 2, X2; gamma=0.02))
    @test_throws ArgumentError channel(:bad, -0.5, 2, X2)
end

@testset "C8. Area flux, volume rate and volume coefficient use distinct bases" begin
    chem = Interface(:sources, adjacent=(air,), reactions=[
        InterfaceReaction(:area, [A=>1], [X=>1], AreaFlux(2u"mol/m^2/s")),
        InterfaceReaction(:volume, [A=>1], [X=>1], VolumeRate(3u"mol/m^3/s")),
        InterfaceReaction(:driven, [A=>1], [X=>1], Coefficient(0.5u"m^3/mol/s", Dict(A=>1,B=>1)))
    ])
    model = couple(air, [InterfaceInstance(:bin, chem, area_per_volume=4)]; checks=true)
    u, du = initial(model; a=2.0, b=7.0)
    d = diagnostics(model, u, 0.0; gas=A, instance_id=:bin, temperature=T)
    @test map(s -> s.R, d.steps) == [8,3,7]
    @test du[state_index(model.sys, "A")] == -18
    @test du[state_index(model, :bin, X)] == 18
    @test ismissing(d.steps[2].j) && ismissing(d.gamma_net)
    for law in (AreaFlux(1), VolumeRate(1), Coefficient(1, Dict(A=>1)), Uptake(A, Velocity(1)))
        @test_throws ArgumentError InterfaceReaction(:bad, [A=>1], [X=>1], law; orders=Dict(A=>1))
    end
    @test_throws ArgumentError InterfaceInstance(:bin, chem)
    @test_throws ArgumentError InterfaceInstance(:bin, chem; radius=1e-6, number_density=1,
                                                 area_per_volume=0.1)
    @test_throws ArgumentError InterfaceInstance(:bin, chem; number_density=1)
    @test_throws ArgumentError VolumeRate(1u"mol/m^2/s")
    @test_throws ArgumentError Coefficient(1u"m/s", Dict(A=>1))
    @test_throws ArgumentError Coefficient(1, Dict(A=>NaN))
    @test_throws ArgumentError SurfaceMassAction(1; length_unit=:wrong)
    @test_throws ArgumentError SurfaceMassAction(1; quantity_unit=:wrong)
    @test_throws ArgumentError SurfaceMassAction(1; coverage_energy=Dict(A=>1.0))
    @test_throws ArgumentError InterfaceReaction(:bad, [A=>1], [X=>1], SurfaceMassAction(1u"s^-1"))
    @test_throws ArgumentError InterfaceReaction(:bad, [A=>1], [X=>1], SurfaceMassAction(1);
                                                  orders=Dict(B=>1))
end

@testset "C8. Site-conditioned collision probabilities" begin
    s = SurfacePhase(:mat; site_density=2e-6)
    v, As = Vacancy(s), Adsorbate(s, :A; composition_of=A)
    ads = InterfaceReaction(:in, [A=>1,v=>1], [As=>1], Sticking(A, 0.9))
    er = InterfaceReaction(:hit, [A=>1,As=>1], [X2=>1,v=>1], DirectHit(A, As, 0.95))
    net = InterfaceReaction(:net, [A=>1], [X=>1], Uptake(A, LocalGamma(0.1)))
    @test Interface(:mat; adjacent=(air,), surface=s, reactions=[ads,er]) isa Interface
    @test_throws ArgumentError Interface(:mat; adjacent=(air,), surface=s, reactions=[ads,er,net])
    @test_throws ArgumentError InterfaceReaction(:bad, [A=>1,v=>1], [As=>1], DirectHit(A,As,1))
    @test_throws ArgumentError InterfaceReaction(:bad, [A=>1,v=>1], [As=>1], Sticking(A,1);
                                                  orders=Dict(A=>2))
    @test_throws ArgumentError InterfaceReaction(:bad, [A=>1], [As=>1], VolumeRate(1);
        balance=:lumped, families=Dict(:X=>Dict(A=>1,As=>1)), reason="test")
    @test_throws ArgumentError InterfaceReaction(:bad, [A=>1], [B=>1], VolumeRate(1);
        balance=:lumped, families=Dict(:X=>Dict(A=>1,B=>2)), reason="test")
    @test_throws ArgumentError InterfaceReaction(:bad, [A=>1], [B=>1], VolumeRate(1);
        balance=:lumped, families=Dict(:X=>Dict(A=>1,B=>1)))
end

@testset "An empirical step can explicitly leave composition unverified" begin
    reason = "No element table for the aggregate product"
    @test_throws ArgumentError InterfaceReaction(:bad, [A=>1], [B=>1], VolumeRate(1);
        balance=:lumped, reason)
    rx = InterfaceReaction(:unknown, [A=>1], [B=>1], VolumeRate(1);
        balance=:lumped, families=Dict(), reason)
    @test isempty(rx.ledger.families)
    @test isnothing(rx.ledger.external)
    @test rx.ledger.reason == reason
    s = SurfacePhase(:mat; site_density=1)
    @test_throws ArgumentError InterfaceReaction(:lost, [Vacancy(s)=>1], [B=>1], VolumeRate(1);
        balance=:lumped, families=Dict(), reason)
end

@testset "Diagnostic inputs follow the physical bounds of the compiled system" begin
    s = SurfacePhase(:mat; site_density=1)
    v, As = Vacancy(s), Adsorbate(s, :A; composition_of=A)
    step = InterfaceReaction(:off, [As=>1], [A=>1,v=>1], Desorption(2))
    chem = Interface(:desorb; adjacent=(air,), surface=s, reactions=[step])
    inst = InterfaceInstance(:wall, chem; area_per_volume=1)
    model = couple(air, [inst]; checks=true)
    u0 = initial_state(model, Dict("A"=>0.0,"B"=>0.0); coverages=Dict(:wall=>Dict(As=>0.5)))
    u = build_problem(model, u0, (0.0, 1.0)).u0
    check(inputs) = diagnostics(model, u, 0.0; gas=A, instance_id=:wall, temperature=T, inputs)
    k = interface_parameter(inst, :desorption; step_id=:off)
    d = only(check(Dict(k=>4.0)).steps)
    @test d.R == 2.0
    @test d.k == 4.0
    @test_throws ArgumentError check(Dict(k=>-1.0))
    @test_throws ArgumentError check(Dict(k=>Inf))
    @test_throws ArgumentError check(Dict(interface_parameter(inst, :area)=>0.0))
end

struct MissingRate <: AbstractKinetics end
ChemMechSim.needs_T(::MissingRate) = false
ChemMechSim.symbolic_rate(::MissingRate, ::ReactionData, ::ChemMechSim.RateCtx) = nothing

struct Forbidden <: AbstractKinetics end
ChemMechSim.needs_T(::Forbidden) = error("replaced gas row queried for temperature")
ChemMechSim.needs_P(::Forbidden) = error("replaced gas row queried for pressure")
ChemMechSim.symbolic_rate(::Forbidden, ::ReactionData, ::ChemMechSim.RateCtx) =
    error("replaced gas row evaluated")

@testset "A replaced gas row never enters lowering or stoichiometry" begin
    broken = ReactionData(reactants=Dict(10=>1.0), products=Dict(20=>1.0), kinetics=MissingRate())
    @test_throws MethodError ChemPhaseSystem(Mechanism(; species, reactions=[broken]); checks=true)
    old = ReactionData(reactants=Dict(10=>1.0), products=Dict(20=>1.0), kinetics=Forbidden())
    active = ReactionData(reactants=Dict(20=>1.0), products=Dict(10=>1.0),
                          kinetics=ElementaryArrhenius(0.5,0,0))
    phase = GasPhase(:air, Mechanism(; species, reactions=[old, active]))
    a, b = Gas(phase,:A), Gas(phase,:B)
    step = InterfaceReaction(:conversion, [a=>1], [b=>1], Coefficient(2.0, Dict(a=>1));
                             source_id=:event)
    box = InterfaceInstance(:box, Interface(:volume, adjacent=(phase,), reactions=[step]))
    model = couple(phase, [box]; checks=true, replaces=Dict(1=>:event))
    @test phase.mech.reactions[1] === old
    @test phase.mech.reactions[2] === active
    @test :k_2_A in getname.(parameters(model.sys))
    u, du = initial(model; a=3.0, b=2.0)
    @test du[state_index(model.sys, "A")] == -5
    @test du[state_index(model.sys, "B")] == 5
    d = diagnostics(model, u, 0.0; source_id=:event, gas=a, temperature=T)
    @test d.net == 6
    @test_throws ArgumentError couple(phase, []; replaces=Dict(1=>:event))
    @test_throws ArgumentError couple(phase, [box]; replaces=Dict(1=>:missing))
    @test_throws ArgumentError couple(phase, [box]; replaces=Dict(3=>:event))
    @test_throws ArgumentError couple(phase, [box]; replaces=Dict(1=>:event,2=>:event))
end

end
