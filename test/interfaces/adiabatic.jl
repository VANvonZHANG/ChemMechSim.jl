module AdiabaticWallTests

using Test
using ChemMechSim
using ChemMechSim.Interfaces
using ModelingToolkit: getname, parameters, unknowns
using OrdinaryDiffEq: Tsit5
using SciMLBase: successful_retcode

include(joinpath(@__DIR__, "..", "..", "examples", "interfaces", "adiabatic_wall.jl"))

@testset "C11: exothermic, endothermic and inactive walls" begin
    for (offset, velocity) in ((600.0, 0.5), (-600.0, 0.5), (600.0, 0.0))
        (; model, sol) = AdiabaticWall.wall_conversion(; offset, velocity)
        sys = extract_system(model)
        @test count(==(:T), getname.(unknowns(sys))) == 1
        @test :T ∉ getname.(parameters(sys))
        @test :P ∉ getname.(unknowns(sys))
        a, b, T = (sol[state_index(sys, name), :] for name in ("A", "B", "T"))
        remaining = exp.(-2velocity .* sol.t)
        @test maximum(abs, a ./ 0.4 - remaining) <= 1e-6
        @test maximum(abs, (a + b) ./ 0.4 .- 1) <= 1e-8
        @test maximum(abs, T .- 600 .- offset/3 .* (1 .- remaining)) / 600 <= 1e-6
        @test maximum(abs, T .- 600 .- offset/3 .* (1 .- a ./ 0.4)) / 600 <= 1e-8
        if iszero(velocity)
            du = similar(sol.prob.u0)
            sol.prob.f(du, sol.prob.u0, sol.prob.p, 0.0)
            @test all(iszero, du)
            @test maximum(abs, T .- 600) <= 8eps(600.0)
        else
            @test sign(T[end] - T[1]) == sign(offset)
        end
    end
end

function fixture(; cp=4.0, slope=0.0, missing_thermo=false)
    coeff = (cp, slope, 0.0, 0.0, 0.0, 0.0, 0.0)
    th = NASA7(coeff, coeff, 200.0, 1000.0, 3500.0)
    sp = [SpeciesData(; id, name, elements=Dict("X"=>1),
                      thermo=missing_thermo && id==5 ? nothing : th)
          for (id, name) in ((2, "A"), (5, "B"))]
    rx = ReactionData(reactants=Dict(2=>1.0), products=Dict(5=>1.0),
                      kinetics=ElementaryArrhenius(0.2, 0, 0))
    air = GasPhase(:gas, Mechanism(species=sp, reactions=[rx]))
    A, B = Gas(air, :A), Gas(air, :B)
    step = InterfaceReaction(:return, [B=>1], [A=>1], SurfaceMassAction(0.5, Ea=500.0))
    wall = InterfaceInstance(:wall, Interface(:reverse, adjacent=(air,), reactions=[step]),
                             area_per_volume=2.0)
    return (; air, wall, A, B)
end

const gas = Dict("A"=>0.2, "B"=>0.3)
const span = (0.0, 1.0)

@testset "C13: isothermal defaults and empty interface delegation" begin
    (; air, wall) = fixture(missing_thermo=true)
    default = couple(air, [wall])
    explicit = couple(air, [wall]; energy=:isothermal)
    @test_throws "B" couple(air, [wall]; energy=:adiabatic)
    for vars in (unknowns, parameters)
        @test getname.(vars(extract_system(default))) == getname.(vars(extract_system(explicit)))
    end
    @test :T ∉ getname.(unknowns(extract_system(default)))
    @test :T in getname.(parameters(extract_system(default)))
    function run(model)
        u0 = initial_state(model, gas)
        return simulate(model, span; u0, temperature=500.0, solver=Tsit5(), saveat=0.1)
    end
    ref, sol = run(default), run(explicit)
    @test successful_retcode(ref) && successful_retcode(sol)
    @test ref.t == sol.t && ref.u == sol.u

    air = fixture().air
    direct = ChemPhaseSystem(air.mech; config=convenience_config(:adiabatic_constV))
    pure_u0 = merge(gas, Dict("T"=>500.0))
    reference = build_problem(direct, pure_u0, span)
    function rate(p)
        du = similar(p.u0)
        p.f(du, p.u0, p.p, 0.0)
        return du
    end
    for empty in (couple(air, []; energy=:adiabatic), couple(air, []; mode=:adiabatic_constV))
        @test empty isa ChemPhaseSystem
        @test empty.config == direct.config
        for vars in (unknowns, parameters)
            @test getname.(vars(extract_system(empty))) == getname.(vars(extract_system(direct)))
        end
        problem = build_problem(empty, pure_u0, span)
        @test problem.u0 == reference.u0
        @test rate(problem) == rate(reference)
    end
    @test_throws ArgumentError couple(air, []; energy=:adiabatic, mode=:fixedT)
end

@testset "C13: closed-system boundaries and thermal domain" begin
    (; air, wall, A, B) = fixture()
    closed(inst) = couple(air, [inst]; energy=:adiabatic)
    @test_throws ArgumentError couple(air, [wall]; energy=:unknown)
    for mode in (:fixedT, :adiabatic_constP, :adiabatic_constV)
        @test_throws ArgumentError couple(air, [wall]; energy=:adiabatic, mode)
    end
    bath = Bath(:source; composition_of=A, concentration=1.0)
    feed = InterfaceReaction(:feed, [bath=>1], [B=>1], Uptake(bath, Velocity(1.0)))
    open = Interface(:supply, adjacent=(air, bath), reactions=[feed])
    @test_throws "bath" closed(InterfaceInstance(:feed, open, area_per_volume=1.0))
    for external in (nothing, Dict(:X=>-1.0))
        lost = InterfaceReaction(:loss, [A=>1], [], Uptake(A, Velocity(1.0));
                                 balance=:lumped, reason="untracked sink", families=Dict(), external)
        sink = Interface(:sink, adjacent=(air,), reactions=[lost])
        @test_throws "external" closed(InterfaceInstance(:sink, sink, area_per_volume=1.0))
    end

    model = closed(wall)
    u0 = initial_state(model, gas)
    for temperature in (nothing, 0.0, -1.0, Inf, NaN)
        @test_throws ArgumentError build_problem(model, u0, span; temperature)
    end
    @test_throws ArgumentError build_problem(model, merge(u0, Dict("T"=>310.0)), span; temperature=320.0)
    @test_throws ArgumentError build_problem(model, u0, span; temperature=320.0, params=[:T=>320.0])
    for parameter in (:R_gas, :sp2_a1l, :Tmid_sp2)
        @test_throws "mechanism" build_problem(model, u0, span; temperature=320.0,
                                                params=[parameter=>1.0])
    end
    for kwargs in ((; jac=true), (; jac_chunked=true), (; jac_strategy=:reaction_sharded),
                   (; param_vjp=true))
        @test_throws ArgumentError build_problem(model, u0, span; temperature=320.0, kwargs...)
    end
    for cp in (1.0, 0.5)
        bad = fixture(; cp)
        ad = couple(bad.air, [bad.wall]; energy=:adiabatic)
        @test_throws "heat capacity" build_problem(ad, u0, span; temperature=600.0)
    end
    @test_throws "heat capacity" build_problem(model, Dict("A"=>0.0, "B"=>0.0), span; temperature=300.0)
    falling = fixture(cp=2.0, slope=-0.002)
    ad = couple(falling.air, [falling.wall]; energy=:adiabatic)
    prob = build_problem(ad, u0, span; temperature=300.0)
    @test u0 == gas
    @test_throws "temperature" diagnostics(ad, prob.u0, 0.0; gas=falling.A, instance_id=:wall,
                                           temperature=300.0)
    invalid = prob.kwargs[:isoutofdomain]
    @test !invalid(prob.u0, prob.p, 0.0)
    for bad_T in (0.0, -1.0, NaN, Inf, 500.0, 600.0)
        trial = copy(prob.u0)
        trial[state_index(extract_system(ad), "T")] = bad_T
        @test invalid(trial, prob.p, 0.0)
        @test_throws DomainError prob.f(similar(trial), trial, prob.p, 0.0)
    end
end

@testset "A pure surface rearrangement contributes no gas energy" begin
    air = GasPhase(:gas, Mechanism(species=fixture().air.mech.species, reactions=ReactionData[]))
    solid = SurfacePhase(:solid, site_density=0.025)
    ads = Adsorbate(solid, :ads, composition_of=Gas(air, :A))
    rearranged = Adsorbate(solid, :rearranged, composition_of=Gas(air, :A))
    step = InterfaceReaction(:move, [ads=>1], [rearranged=>1], SurfaceMassAction(1.0))
    chem = Interface(:isomerization, adjacent=(air,), surface=solid, reactions=[step])
    wall = InterfaceInstance(:wall, chem, area_per_volume=1.0)
    model = couple(air, [wall]; energy=:adiabatic, site_balance=:eliminate)
    u0 = initial_state(model, gas; coverages=Dict(:wall=>Dict(ads=>0.4)))
    prob = build_problem(model, u0, span; temperature=600.0)
    du = similar(prob.u0)
    prob.f(du, prob.u0, prob.p, 0.0)
    @test du[state_index(model, :wall, ads)] ≈ -0.01
    @test du[state_index(model, :wall, rearranged)] ≈ 0.01
    @test iszero(du[state_index(extract_system(model), "T")])
end

end
