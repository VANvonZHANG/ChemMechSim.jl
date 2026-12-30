module ReducedSiteTests
using Test
include(joinpath(@__DIR__, "..", "..", "examples", "interfaces", "aerosol.jl"))

@testset "Reduced site pools: two instances, bidentate adsorbates, fractional orders" begin
    (; air, solid, v, A) = aerosol_chemistry()
    bound = Adsorbate(solid, :bound; sites=2, composition_of=A)
    rx = InterfaceReaction(:bind, [A=>1, v=>2], [bound=>1], Sticking(A, 0.02); orders=Dict(v=>2.3))
    chem = Interface(:bind; adjacent=(air,), surface=solid, reactions=[rx])
    instances = [
        InterfaceInstance(:a, chem; area_per_volume=0.01),
        InterfaceInstance(:b, chem; area_per_volume=0.02),
    ]
    @test_throws ArgumentError couple(air, instances; site_balance=:unknown)
    explicit = couple(air, instances)
    reduced = couple(air, instances; site_balance=:eliminate)
    gas = Dict("A"=>1e-8, "B"=>0.0, "AB"=>0.0)
    coverages = Dict(:a=>Dict(bound=>1.0), :b=>Dict(bound=>0.25))
    u0 = initial_state(reduced, gas; coverages)
    @test length(u0) == length(initial_state(explicit, gas; coverages)) - 2
    @test_throws ArgumentError state_index(reduced, :a, v)
    span = (0.0, 5.0)
    opts = (; temperature=298.0, abstol=1e-21, reltol=1e-10, saveat=0.5)
    sol = simulate(reduced, span; u0, opts...)
    orig = simulate(explicit, span; u0=initial_state(explicit, gas; coverages), opts...)
    @test successful_retcode(sol) && successful_retcode(orig)
    @test iszero(vacancy_concentration(reduced, :a, sol.u[1]))
    @test vacancy_concentration(reduced, :b, sol.u[1]) ≈ 3e-8
    for (inst, cap) in zip(instances, (2e-8, 4e-8))
        idx = state_index(reduced, inst.id, bound)
        for (u, old) in zip(sol.u, orig.u)
            free = vacancy_concentration(reduced, inst.id, u)
            @test free + 2u[idx] ≈ cap rtol=2eps()
            @test free ≈ vacancy_concentration(explicit, inst.id, old) atol=1e-18
            d = diagnostics(reduced, u, 0.0; instance_id=inst.id, gas=A, temperature=298.0)
            @test d.coverages[v] ≈ free/cap atol=1e-15
        end
    end
    i = state_index(reduced, :a, bound)
    trial = copy(sol.u[1])
    trial[i] *= 1.01
    du = similar(trial)
    sol.prob.f(du, trial, sol.prob.p, 0.0)
    @test all(isfinite, du)
    @test sol.prob.kwargs[:isoutofdomain](trial, sol.prob.p, 0.0)
    bad = copy(u0)
    bad[String(ChemMechSim.Interfaces._state_name(first(instances), bound))] = 9e-8
    @test_throws ArgumentError build_problem(reduced, bad, span; temperature=298.0)
end
end
