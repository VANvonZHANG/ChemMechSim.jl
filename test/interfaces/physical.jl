module InterfacePhysicsTests

using Test
using ChemMechSim
using ChemMechSim.Interfaces
using OrdinaryDiffEq: solve, Tsit5, ReturnCode

const R = 8.31446261815324  # Cantera 3.2.0, J/(mol K)
const T = 298.0
const density = 2e-6

function gas_fixture()
    mass = 8R * T / (π * 400^2)
    sp = SpeciesData(id=17, name="A", elements=Dict("X"=>1), molecular_weight=mass)
    air = GasPhase(:air, Mechanism(species=[sp], reactions=ReactionData[]))
    return air, Gas(air, :A)
end

function initial_rhs(prob)
    du = similar(prob.u0)
    prob.f(du, prob.u0, prob.p, first(prob.tspan))
    return du
end

@testset "C1: linear uptake and a gas film" begin
    air, A = gas_fixture()
    particle = Inventory(:particle, composition_of=A)
    C0 = 1e-8
    for (area, γ, film, k) in ((0.01, 0.01, nothing, 0.01),
                               (0.01, 0.01, GasFilm(1.0), 0.005),
                               (0.0, 0.01, GasFilm(1.0), 0.0),
                               (0.01, 0.0, GasFilm(1.0), 0.0))
        rx = InterfaceReaction(:loss, [A=>1], [particle=>1], Uptake(A, LocalGamma(γ)))
        capture = Interface(:capture, adjacent=(air,), reactions=[rx])
        dust = InterfaceInstance(:dust, capture, area_per_volume=area, film=film)
        model = couple(air, [dust]; checks=true)
        u0 = initial_state(model, Dict("A"=>C0))
        prob = build_problem(model, u0, (0.0, 100.0); temperature=T)
        ia = state_index(extract_system(model), "A")
        ip = state_index(model, :dust, particle)
        du = initial_rhs(prob)
        if iszero(k)
            @test iszero(du[ia]) && iszero(du[ip])
            continue
        end
        @test -du[ia] / C0 ≈ k rtol=1e-12
        @test du[ip] ≈ k * C0 rtol=1e-12
        sol = solve(prob, Tsit5(); abstol=1e-20, reltol=1e-10, saveat=20.0)
        @test sol.retcode == ReturnCode.Success
        for (u, t) in zip(sol.u, sol.t)
            @test u[ia] / C0 ≈ exp(-k * t) atol=1e-6
            @test u[ia] + u[ip] ≈ C0 rtol=1e-8
        end
    end
end

@testset "C3: fixed bath, independent surface capacities" begin
    air, A = gas_fixture()
    C, α, kd, θ0 = 1e-6, 0.02, 2.0, 0.2
    feed = Bath(:feed, composition_of=A, concentration=C)
    solid = SurfacePhase(:material, site_density=density)
    v = Vacancy(solid)
    As = Adsorbate(solid, :A, composition_of=A)
    chem = Interface(:exchange, adjacent=(air, feed), surface=solid, reactions=[
        InterfaceReaction(:adsorb, [feed=>1, v=>1], [As=>1], Sticking(feed, α)),
        InterfaceReaction(:desorb, [As=>1], [feed=>1, v=>1], Desorption(kd))
    ])
    areas = (:wall=>0.01, :fine=>0.02)
    instances = [InterfaceInstance(id, chem, area_per_volume=a) for (id, a) in areas]
    model = couple(air, instances; checks=true)
    coverages = Dict(id=>Dict(As=>θ0) for (id, _) in areas)
    u0 = initial_state(model, Dict("A"=>0.0); coverages)
    prob = build_problem(model, u0, (0.0, 2.0); temperature=T)
    du = initial_rhs(prob)
    sol = solve(prob, Tsit5(); abstol=1e-20, reltol=1e-10, saveat=0.25)
    @test sol.retcode == ReturnCode.Success
    ig = state_index(extract_system(model), "A")
    @test all(u -> iszero(u[ig]), sol.u)
    λ = α * 400 * C / (4density)
    θeq = λ / (λ + kd)
    for (id, a) in areas
        B = a * density
        ia, iv = state_index(model, id, As), state_index(model, id, v)
        @test du[ia] ≈ B * (λ * (1-θ0) - kd * θ0) rtol=1e-12
        d = diagnostics(model, prob.u0, 0.0; temperature=T, instance_id=id, gas=feed)
        adsorption = only(s for s in d.steps if s.step_id == :adsorb)
        desorption = only(s for s in d.steps if s.step_id == :desorb)
        @test adsorption.j ≈ α * 100 * C * (1-θ0) rtol=1e-12
        @test adsorption.R ≈ B * λ * (1-θ0) rtol=1e-12
        @test adsorption.exchange[feed] ≈ -adsorption.R rtol=1e-12
        @test desorption.exchange[feed] ≈ B * kd * θ0 rtol=1e-12
        for (u, t) in zip(sol.u, sol.t)
            @test u[ia] / B ≈ θeq + (θ0-θeq) * exp(-(λ+kd) * t) atol=1e-6
            @test u[ia] + u[iv] ≈ B rtol=1e-8
        end
    end
end

@testset "C4: desorption into a finite, initially empty gas" begin
    air, A = gas_fixture()
    solid = SurfacePhase(:material, site_density=density)
    v = Vacancy(solid)
    As = Adsorbate(solid, :A, composition_of=A)
    chem = Interface(:exchange, adjacent=(air,), surface=solid, reactions=[
        InterfaceReaction(:adsorb, [A=>1, v=>1], [As=>1], Sticking(A, 0.02)),
        InterfaceReaction(:desorb, [As=>1], [A=>1, v=>1], Desorption(2.0))
    ])
    a = 0.01
    B = a * density
    model = couple(air, [InterfaceInstance(:wall, chem, area_per_volume=a)]; checks=true)
    u0 = initial_state(model, Dict("A"=>0.0); coverages=Dict(:wall=>Dict(As=>1.0)))
    prob = build_problem(model, u0, (0.0, 1.0); temperature=T)
    ig = state_index(extract_system(model), "A")
    ia, iv = state_index(model, :wall, As), state_index(model, :wall, v)
    du = initial_rhs(prob)
    @test du[ig] ≈ 2B rtol=1e-12
    @test du[iv] ≈ 2B rtol=1e-12
    @test du[ia] ≈ -2B rtol=1e-12
    d = diagnostics(model, prob.u0, 0.0; temperature=T, instance_id=:wall, gas=A)
    @test ismissing(d.gamma_net)
    sol = simulate(model, prob.tspan; u0, temperature=T, abstol=1e-20, reltol=1e-10, saveat=0.1)
    @test sol.retcode == ReturnCode.Success
    @test sol.u[end][ig] > 0
    for u in sol.u
        @test u[ig] + u[ia] ≈ B rtol=1e-8
        @test u[iv] + u[ia] ≈ B rtol=1e-8
    end
    u = sol.u[end]
    d = diagnostics(model, u, sol.t[end]; temperature=T, instance_id=:wall, gas=A)
    expected = 0.02 * u[iv] / B - 2 * u[ia] / (a * 100 * u[ig])
    @test d.gamma_net ≈ expected rtol=1e-12
    @test d.gamma_net < 0
    @test abs(d.site_residual) <= 1e-8B
end

@testset "CT2: Cantera 3.2.0 ptcombust.yaml, H + PT(S) => H(S)" begin
    temperature, pressure = 900.0, 101325.0  # K, Pa
    mass, Γ = 0.001008, 2.7063e-5  # kg/mol, mol sites/m²
    species = [SpeciesData(id=1, name="H", elements=Dict("H"=>1), molecular_weight=mass),
               SpeciesData(id=2, name="AR", elements=Dict("Ar"=>1), molecular_weight=0.039948)]
    gas = GasPhase(:gas, Mechanism(; species, reactions=ReactionData[]))
    H = Gas(gas, :H)
    pt = SurfacePhase(:Pt, site_density=Γ)
    v = Vacancy(pt)
    Hs = Adsorbate(pt, :H, composition_of=H)
    chem = Interface(:Pt_surf, adjacent=(gas,), surface=pt, reactions=[
        InterfaceReaction(:row3, [H=>1, v=>1], [Hs=>1], Sticking(H, 1.0))
    ])
    total = pressure / (R * temperature)
    H0 = 2e-6 * total
    for (area, fraction, vacancy) in ((0.5, 0.843339958087, 0.186467756496),
                                      (1.0, 0.704652530501, 0.204452540691))
        B = area * Γ
        wall = InterfaceInstance(:wall, chem, area_per_volume=area)
        model = couple(gas, [wall]; checks=true)
        u0 = initial_state(model, Dict("H"=>H0, "AR"=>total-H0);
                           coverages=Dict(:wall=>Dict(Hs=>0.5)))
        prob = build_problem(model, u0, (0.0, 1e-3); temperature)
        ih = state_index(extract_system(model), "H")
        iv, ihs = state_index(model, :wall, v), state_index(model, :wall, Hs)
        speed = sqrt(R * temperature / (2π * mass))
        @test -initial_rhs(prob)[ih] ≈ area * speed * H0 * 0.5 rtol=1e-12
        sol = solve(prob, Tsit5(); abstol=1e-20, reltol=1e-10, saveat=1e-4)
        @test sol.retcode == ReturnCode.Success
        @test sol.u[end][ih] / H0 ≈ fraction rtol=1e-6
        @test sol.u[end][iv] / B ≈ vacancy rtol=1e-6
        for u in sol.u
            @test u[ih] + u[ihs] ≈ H0 + 0.5B rtol=1e-8
            @test u[iv] + u[ihs] ≈ B rtol=1e-8
        end
    end
end

end
