module InterfaceValidationTests

using Test
using ChemMechSim
using ChemMechSim.Interfaces
using DynamicQuantities: @u_str

const T = 298.0
const mass = 8 * 8.31446261815324 * T / (π * 400^2)
const mech = Mechanism(species=[
    SpeciesData(id=1, name="A", elements=Dict("H"=>1), molecular_weight=mass),
    SpeciesData(id=2, name="B", elements=Dict("O"=>1), molecular_weight=mass)
], reactions=ReactionData[])
const air = GasPhase(:air, mech)
const A, B = Gas(air, :A), Gas(air, :B)
const p = Inventory(:A, composition_of=A)
const sink = Uptake(A, LocalGamma(0.01))
const loss = InterfaceReaction(:loss, [A=>1], [p=>1], sink)
const capture = Interface(:capture, adjacent=(air,), reactions=[loss])
const dust = InterfaceInstance(:dust, capture, area_per_volume=0.01)

@testset "Interface input boundaries" begin
    @test_throws ArgumentError Gas(air, :C)
    @test_throws ArgumentError GasFilm(0)
    @test_throws ArgumentError LocalGamma(NaN)
    @test_throws ArgumentError Sticking(A, 1.01)
    @test_throws ArgumentError Desorption(-1)
    @test_throws ArgumentError InterfaceInstance(:dust, capture, area_per_volume=-0.01)
    @test_throws ArgumentError InterfaceInstance(:dust, capture, area_per_volume=1u"m")
    @test_throws ArgumentError InterfaceReaction(:wrong, [A=>1], [B=>1], sink)
    @test_throws ArgumentError InterfaceReaction(:tiny, [A=>1e-14], [], sink)
    @test_throws ArgumentError InterfaceReaction(:return, [A=>2], [A=>1, p=>1], sink)
    @test_throws ArgumentError InterfaceReaction(:unknown, [A=>1],
        [Inventory(:unknown, elements=Dict())=>1], sink)
    ion = Gas(air, :A, charge=1)
    @test_throws ArgumentError InterfaceReaction(:charge, [ion=>1], [p=>1], Uptake(ion, Velocity(1)))
    pi = Inventory(:ion, composition_of=ion)
    r = InterfaceReaction(:ion, [ion=>1], [pi=>1], Uptake(ion, Velocity(1)))
    second = Interface(:ionic, adjacent=(air,), reactions=[r])
    other = InterfaceInstance(:other, second, area_per_volume=0.1)
    @test_throws ArgumentError couple(air, [dust, other])
    @test_throws ArgumentError couple(air, [dust, dust])
    @test_throws ArgumentError couple(air, [dust]; mode=:fixedT)
    duplicate = InterfaceReaction(:other, [A=>1], [p=>1], sink; path_id=:loss)
    @test_throws ArgumentError Interface(:dup, adjacent=(air,), reactions=[loss, duplicate])
    for law in (EffectiveGamma(0.01), Velocity(1.0))
        rx = InterfaceReaction(:known, [A=>1], [p=>1], Uptake(A, law))
        chem = Interface(:capture, adjacent=(air,), reactions=[rx])
        @test_throws ArgumentError InterfaceInstance(:bad, chem, area_per_volume=1, film=GasFilm(1))
    end

    solid = SurfacePhase(:wall, site_density=2e-6)
    As, v = Adsorbate(solid, :A, sites=2, composition_of=A), Vacancy(solid)
    @test_throws ArgumentError InterfaceReaction(:sites, [A=>1,v=>1], [As=>1], Sticking(A, 1))
    ads = InterfaceReaction(:ads, [A=>1,v=>2], [As=>1], Sticking(A, 1))
    @test_throws ArgumentError Interface(:wrong, adjacent=(air,), reactions=[ads])
    chem = Interface(:ads, adjacent=(air,), surface=solid, reactions=[ads])
    @test_throws ArgumentError InterfaceInstance(:bad, chem, area_per_volume=0)
    @test_throws ArgumentError InterfaceInstance(:bad, chem, area_per_volume=1, film=GasFilm(1))
    model = couple(air, [InterfaceInstance(:wall, chem, area_per_volume=1)]; checks=true)
    init(θ) = initial_state(model, Dict("A"=>1e-8, "B"=>0.0); coverages=Dict(:wall=>Dict(As=>θ)))
    @test_throws ArgumentError init(1.1)
    @test_throws ArgumentError init(-0.1)
    u0 = init(0.6)
    span = (0.0, 1.0)
    for bad in ((; jac=true), (; jac_chunked=true), (; jac_strategy=:reaction_sharded),
                (; param_vjp=true), (; negative_tolerance=[1e-15]), (; params=[:T=>300.0]))
        @test_throws ArgumentError build_problem(model, u0, span; temperature=T, bad...)
    end
    @test_throws ArgumentError build_problem(model, u0, span)
    @test_throws ArgumentError build_problem(model, u0, span; temperature=0)
    @test_throws ArgumentError build_problem(model, u0, span; temperature=Inf)
    prob = build_problem(model, u0, span; temperature=T)
    @test prob.u0[state_index(model, :wall, As)] ≈ 0.3 * 2e-6 rtol=1e-12
    @test prob.u0[state_index(model, :wall, v)] ≈ 0.4 * 2e-6 rtol=1e-12
end

@testset "One film per gas and local stoichiometry" begin
    k = LocalGamma(0.005)
    paired = Inventory(:pair, elements=Dict("H"=>2))
    bp = Inventory(:B, composition_of=B)
    chem = Interface(:parallel, adjacent=(air,), reactions=[
        InterfaceReaction(:single, [A=>1], [p=>1], Uptake(A, k)),
        InterfaceReaction(:pair, [A=>2], [paired=>1], Uptake(A, k)),
        InterfaceReaction(:other, [B=>1], [bp=>1], Uptake(B, LocalGamma(0.01)))
    ])
    wall = InterfaceInstance(:wall, chem, area_per_volume=0.01, film=GasFilm(1))
    model = couple(air, [wall]; checks=true)
    u0 = initial_state(model, Dict("A"=>1.0,"B"=>2.0))
    prob = build_problem(model, u0, (0.0, 1.0); temperature=T)
    du = similar(prob.u0)
    prob.f(du, prob.u0, prob.p, 0.0)
    @test du[state_index(model, :wall, p)] ≈ 0.0025 rtol=1e-12
    @test du[state_index(model, :wall, paired)] ≈ 0.00125 rtol=1e-12
    @test du[state_index(model, :wall, bp)] ≈ 0.01 rtol=1e-12
    d = diagnostics(model, prob.u0, 0.0; temperature=T, instance_id=:wall, gas=A)
    @test length(d.steps) == 2
    @test d.net ≈ 0.005 rtol=1e-12
    @test d.gamma_net ≈ 0.005 rtol=1e-12
end

struct DrivenLoss <: InterfaceRate
    driver::Gas
end
ChemMechSim.Interfaces.dependencies(law::DrivenLoss) = (A, law.driver)
ChemMechSim.Interfaces.rate_basis(::DrivenLoss) = :volume
function ChemMechSim.Interfaces.evaluate(law::DrivenLoss, view)
    k = rate_parameter(view, :k, 0.5, u"m^3/(mol*s)")
    return k * view[A] * view[law.driver]
end

@testset "A volume rate can depend on a gas outside the stoichiometry" begin
    r = InterfaceReaction(:driven, [A=>1], [p=>1], DrivenLoss(B))
    chem = Interface(:custom, adjacent=(air,), reactions=[r])
    model = couple(air, [InterfaceInstance(:bin, chem, area_per_volume=0.0)]; checks=true)
    u0 = initial_state(model, Dict(:A=>1.0, :B=>3.0))
    prob = build_problem(model, u0, (0.0, 1.0); temperature=T)
    du = similar(prob.u0)
    prob.f(du, prob.u0, prob.p, 0.0)
    d = diagnostics(model, prob.u0, 0.0; temperature=T, instance_id=:bin, gas=A)
    @test du[state_index(model, :bin, p)] == d.net == 1.5
    @test ismissing(only(d.steps).j)
    @test ismissing(d.gamma_net)
end

end
