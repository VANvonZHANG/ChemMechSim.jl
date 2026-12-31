module M7SurfaceLimits
using ChemMechSim, ChemMechSim.Interfaces, Test

const data = joinpath(@__DIR__, "..", "..", "examples", "mechanism", "interfaces")
const ozone = read(joinpath(data, "ozone.yaml"), String)
const site_density = 2e-5

function carbon_reactor(change)
    yaml = replace(ozone, change; count=1)
    yaml == ozone && error("Missing ozone fixture entry: $(first(change))")
    mktemp() do path, io
        write(io, yaml)
        close(io)
        mech = load_mechanism(path; phase="carbon")
        BatchReactor(mech; surfaces=[(phase="carbon", area_per_volume=4.)], checks=true)
    end
end

@testset "CT9 sticking probability is bounded before Motz-Wise" begin
    r = carbon_reactor("0.005, b: 0" => "0.005, b: 1")
    p = build_problem(r, (0., 1.))
    @test_throws DomainError surface_rates(r, :carbon, p.u0; temperature=300.)
    @test_throws DomainError p.f(similar(p.u0), p.u0, p.p, 0.)

    r = carbon_reactor("0.005, b: 0" => "0.75, b: 0")
    p = build_problem(r, (0., 1.))
    row = first(surface_rates(r, :carbon, p.u0; temperature=300.))
    @test row.sticking == 0.75
    ozone_speed = sqrt(R_SI * 300 / (2π * 0.047997))
    @test row.kf ≈ 1.2 * ozone_speed / site_density rtol=1e-12
end

@testset "CT9 negative reactant and fractional nonreactant orders" begin
    r = carbon_reactor("orders: {O3X: 1.25}" =>
        "orders: {O3X: -0.25, OX: 1.5}\n  negative-orders: true\n  nonreactant-orders: true")
    @testset "O3X coverage $x" for x in (0., 0.2)
        coverages = Dict(:carbon => Dict("V" => 0.6 - x, "OX" => 0.4, "O3X" => x))
        p = build_problem(r, (0., 1.); coverages)
        row = surface_rates(r, :carbon, p.u0; temperature=300.)[3]
        if iszero(x)
            @test iszero(row.forward)
        else
            expected = row.kf * (x * site_density)^(-0.25) * (0.4 * site_density)^1.5
            @test row.forward ≈ expected rtol=1e-12
        end

        report = diagnostics(r, p.u0, 0.; temperature=300., instance_id=:carbon)
        du = similar(p.u0)
        p.f(du, p.u0, p.p, 0.)
        for ref in keys(report.coverages)
            source = sum(get(step.νR, ref, 0.) for step in report.steps)
            @test du[state_index(r.phase, :carbon, ref)] ≈ source rtol=1e-12
        end
    end
end
end
