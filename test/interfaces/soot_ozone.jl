module SootOzoneTests

using Test
using ChemMechSim
using ChemMechSim.Interfaces
include("../reference_csv.jl")
include("../../examples/interfaces/soot_ozone.jl")
using .SootOzone: expose, half_life, sample

function check_budgets(run)
    (; sol, model, steps, area, bap, converted, stock) = run
    os, ws, v = (state_index(model, :soot, ref) for ref in
                 (steps.os, steps.ws, Vacancy(steps.surface)))
    capacity = area * SootOzone.SITES
    @test maximum(abs(u[v] + u[os] + u[ws] - capacity) for u in sol.u) <= 1e-8 * capacity
    @test maximum(abs(u[bap] + u[converted] - stock) for u in sol.u) <= 1e-8 * stock
    @test minimum(minimum, sol.u) >= -1e-12 * stock

    if run.o3 isa Gas
        o3 = state_index(extract_system(model), "O3")
        h2o = state_index(extract_system(model), "H2O")
        start = first(sol.u)
        @test maximum(abs(u[o3] + u[os] + u[converted] - start[o3]) for u in sol.u) <= 1e-8 * start[o3]
        @test maximum(abs(u[h2o] + u[ws] - start[h2o]) for u in sol.u) <= 1e-8 * start[h2o]
    else
        t = 60.0
        u = sol(t)
        d = diagnostics(model, u, t; instance_id=:soot, temperature=SootOzone.T, gas=run.o3)
        du = similar(u)
        sol.prob.f(du, u, sol.prob.p, t)
        @test -sum(step.exchange[run.o3] for step in d.steps) ≈ du[os] + du[converted] rtol=1e-12
    end
end

@testset "Soot oxidation by ozone" begin
    generator = joinpath(@__DIR__, "../../examples/validation/soot_ozone_ref.py")
    cases = with_reference_csv(readlines, generator, "soot_ozone_ref.csv")
    @test popfirst!(cases) == "boundary,ozone_ppb,rh,area_m_inv,half_s,theta_o3_60,theta_h2o_60,remaining_60,remaining_600"
    @test length(cases) == 8
    dry_half = Dict{Float64,Float64}()
    for row in cases
        fields = split(row, ',')
        boundary = Symbol(fields[1])
        ozone_ppb, rh, area, half, θo, θw, remaining60, remaining600 = parse.(Float64, fields[2:end])
        @testset "$boundary, $ozone_ppb ppb, RH $rh, area $area" begin
            run = expose(; boundary, ozone_ppb, rh, area)
            early, late = sample(run, 60.0), sample(run, 600.0)
            @test half_life(run) ≈ half rtol=1e-6
            @test early.theta_o3 ≈ θo atol=1e-6
            @test early.theta_h2o ≈ θw atol=1e-6
            @test early.remaining ≈ remaining60 atol=1e-6
            @test late.remaining ≈ remaining600 atol=1e-6
            check_budgets(run)
            if boundary === :bath && rh == 0
                dry_half[ozone_ppb] = half_life(run)
                if ozone_ppb == 100
                    start = sample(run, 0.0)
                    @test start.gamma_net ≈ 1e-3 rtol=1e-12
                    @test start.oxidation == 0
                    @test 0 < late.gamma_net < early.gamma_net < start.gamma_net
                    @test 0 < late.oxidation < early.oxidation
                    more = expose(; area=2area, duration=60.0)
                    @test sample(more, 60.0).remaining ≈ early.remaining atol=1e-6
                    @test sample(more, 60.0).oxidation ≈ 2early.oxidation rtol=1e-6
                end
            end
        end
    end
    limit = log(2) / (SootOzone.K * SootOzone.SITES)
    @test dry_half[100] > dry_half[1000] > dry_half[10000] > dry_half[100000] > limit
    @test dry_half[100000] ≈ limit rtol=0.005

    @testset "A single ozone inlet" begin
        run = expose(; kinetics=:equilibrium, rh=0.25)
        x = 1e-3 * sqrt(SootOzone.RT / (2π * 0.048)) * run.o3.concentration * 10
        y = 4e-4 * sqrt(SootOzone.RT / (2π * 0.018)) * run.water.concentration * 1e-4
        λ = SootOzone.K * SootOzone.SITES * x / (SootOzone.SITES + x + y)
        @test half_life(run) ≈ log(2) / λ rtol=1e-6
        @test sample(run, 60.0).remaining ≈ exp(-60λ) atol=1e-6
        start = sample(run, 0.0)
        @test start.oxidation ≈ λ * run.stock rtol=1e-12
        @test start.uptake ≈ start.oxidation rtol=1e-12
        @test ismissing(start.theta_o3)
        explicit = SootOzone.explicit_steps(run.o3, run.water, run.area)
        @test_throws "path ozone_on_soot claimed" Interface(:both;
            adjacent=(run.o3.gas.phase, run.o3, run.water), explicit.surface,
            reactions=vcat(explicit.reactions, run.steps.reactions))
    end

    @testset "Exposure boundaries" begin
        run = expose(; ozone_ppb=0, rh=0.25, duration=60)
        stop = sample(run, 60.0)
        @test ismissing(half_life(run))
        @test ismissing(stop.gamma_net)
        @test stop.remaining == 1
        @test stop.oxidation == stop.uptake == 0
        @test_throws ArgumentError sample(run, 61.0)
        @test_throws ArgumentError expose(; area=0)
        @test_throws ArgumentError expose(; rh=25)
        @test_throws ArgumentError expose(; ozone_ppb=-1)
        @test_throws ArgumentError expose(; duration=Inf)
        @test_throws ArgumentError expose(; boundary=:closed, kinetics=:equilibrium)
    end
end

end
