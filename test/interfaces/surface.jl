module InterfaceSurfaceTests

using Test
include(joinpath(@__DIR__, "..", "..", "examples", "interfaces", "aerosol.jl"))

const T = 298.0
const Γ = 2e-6  # mol sites/m²

function initial_rhs(prob)
    du = similar(prob.u0)
    prob.f(du, prob.u0, prob.p, first(prob.tspan))
    return du
end

@testset "C5: LH and ER on a fully occupied surface" begin
    (; air, chem, As, Bs, AB, v) = aerosol_chemistry()
    area = 0.01
    model = couple(air, [InterfaceInstance(:wall, chem, area_per_volume=area)]; checks=true)
    u0 = initial_state(model, Dict("A"=>1e-8, "B"=>0.0, "AB"=>0.0);
                       coverages=Dict(:wall=>Dict(As=>0.4, Bs=>0.6)))
    prob = build_problem(model, u0, (0.0, 1.0); temperature=T)
    d = diagnostics(model, prob.u0, 0.0; temperature=T, instance_id=:wall, gas=AB)
    @test iszero(d.coverages[v])
    lh = only(s for s in d.steps if s.step_id == :lh)
    er = only(s for s in d.steps if s.step_id == :er)
    @test lh.R ≈ 9.6e-10 rtol=1e-12
    @test er.R ≈ 2.4e-10 rtol=1e-12
    @test lh.νR[v] ≈ 2 * 9.6e-10 rtol=1e-12
    @test er.νR[v] ≈ 2.4e-10 rtol=1e-12

    du = initial_rhs(prob)
    desorb_A, desorb_B = area * Γ * 0.4 * 2, area * Γ * 0.6
    @test du[state_index(extract_system(model), "AB")] ≈ 9.6e-10 + 2.4e-10 rtol=1e-12
    @test du[state_index(extract_system(model), "A")] ≈ desorb_A - 2.4e-10 rtol=1e-12
    @test du[state_index(model, :wall, v)] ≈ desorb_A + desorb_B + 2 * 9.6e-10 + 2.4e-10 rtol=1e-12
end

@testset "C6 and C9: competition, independent sites and equivalent geometries" begin
    (; air, solid, chem, As, Bs, A, B, AB, v) = aerosol_chemistry()
    radius, count = 1e-7, 8e10
    area = 4π * radius^2 * count
    wall = InterfaceInstance(:wall, chem, area_per_volume=area)
    dust = InterfaceInstance(:dust, chem, radius=radius, number_density=count)
    whole = couple(air, [wall]; checks=true)
    sphere = couple(air, [dust]; checks=true)
    gas_u0 = Dict("A"=>5e-7, "B"=>8e-7, "AB"=>0.0)
    θ = Dict(As=>0.2, Bs=>0.3)
    tspan = (0.0, 2.0)
    solve_case(model, coverages) = simulate(model, tspan;
        u0=initial_state(model, gas_u0; coverages), temperature=T,
        reltol=1e-10, abstol=1e-20, saveat=0.25)
    single = solve_case(whole, Dict(:wall=>θ))
    @test successful_retcode(single)
    for (gas, id, sticking) in ((A, :a_in, 0.02), (B, :b_in, 0.01))
        d = diagnostics(whole, single.u[1], 0.0; temperature=T, instance_id=:wall, gas)
        uptake = only(s for s in d.steps if s.step_id == id)
        @test uptake.j ≈ sticking * 100 * gas_u0[gas.species.name] * 0.5 rtol=1e-12
    end
    sphere_u0 = initial_state(sphere, gas_u0; coverages=Dict(:dust=>θ))
    sphere_prob = build_problem(sphere, sphere_u0, tspan; temperature=T)
    dw, ds = initial_rhs(single.prob), initial_rhs(sphere_prob)
    for gas in keys(gas_u0)
        iw, is = state_index(extract_system(whole), gas), state_index(extract_system(sphere), gas)
        @test dw[iw] ≈ ds[is] rtol=1e-12
    end
    for ref in (As, Bs, v)
        @test dw[state_index(whole, :wall, ref)] ≈ ds[state_index(sphere, :dust, ref)] rtol=1e-12
    end

    ids = (:left, :right)
    halves = [InterfaceInstance(id, chem, area_per_volume=area/2) for id in ids]
    split = couple(air, halves; checks=true)
    same = solve_case(split, Dict(:left=>θ, :right=>θ))
    changed = solve_case(split, Dict(:left=>Dict(As=>0.6, Bs=>0.3), :right=>θ))
    @test successful_retcode(same) && successful_retcode(changed)
    @test single.t == same.t == changed.t
    for gas in keys(gas_u0)
        iw, ih = state_index(extract_system(whole), gas), state_index(extract_system(split), gas)
        @test all(isapprox.(single[iw, :], same[ih, :]; rtol=1e-6, atol=1e-18))
    end
    for ref in (As, Bs, v)
        iw = state_index(whole, :wall, ref)
        il, ir = (state_index(split, id, ref) for id in ids)
        @test all(isapprox.(single[iw, :], same[il, :] + same[ir, :]; atol=1e-6 * area * Γ))
    end
    capacity = area * Γ / 2
    for id in ids
        ia, ib, iv = (state_index(split, id, ref) for ref in (As, Bs, v))
        for sol in (same, changed)
            @test all(u -> isapprox(u[ia] + u[ib] + u[iv], capacity; rtol=1e-8), sol.u)
        end
    end
    iv = state_index(split, :right, v)
    @test changed[iv, 1] == same[iv, 1]
    @test changed[iv, 1] ≈ 0.5capacity rtol=1e-12
    @test abs(changed[iv, end] - same[iv, end]) > 1e-6 * capacity

    other = SurfacePhase(:other, site_density=Γ)
    remote = Adsorbate(other, :B, composition_of=B)
    @test_throws ArgumentError begin
        cross = InterfaceReaction(:cross, [As=>1, remote=>1], [AB=>1, v=>2], SurfaceMassAction(1e5))
        Interface(:bad, adjacent=(air,), surface=solid, reactions=[cross])
    end
end

@testset "C10: two sites per adsorbate and first-order dependence on vacancy" begin
    (; air, A, solid, v) = aerosol_chemistry()
    bound = Adsorbate(solid, :bidentate, composition_of=A, sites=2)
    @test_throws ArgumentError InterfaceReaction(:unbalanced, [A=>1, v=>1], [bound=>1], Sticking(A, 0.02))
    rx = InterfaceReaction(:bind, [A=>1, v=>2], [bound=>1], Sticking(A, 0.02);
                           orders=Dict(v=>1.0))
    chem = Interface(:capture, adjacent=(air,), surface=solid, reactions=[rx])
    area = 0.01
    capacity = area * Γ
    model = couple(air, [InterfaceInstance(:wall, chem, area_per_volume=area)]; checks=true)
    gas_u0 = Dict("A"=>1e-8, "B"=>0.0, "AB"=>0.0)
    u0 = initial_state(model, gas_u0; coverages=Dict(:wall=>Dict(bound=>0.6)))
    sol = simulate(model, (0.0, 10.0); u0, temperature=T, reltol=1e-10, abstol=1e-20)
    @test successful_retcode(sol)
    ia, iv = state_index(model, :wall, bound), state_index(model, :wall, v)
    ig = state_index(extract_system(model), "A")
    @test sol[ia, 1] ≈ 0.3capacity rtol=1e-12
    @test sol[iv, 1] ≈ 0.4capacity rtol=1e-12
    du = initial_rhs(sol.prob)
    rate = area * 0.02 * 100 * gas_u0["A"] * 0.4
    @test du[ia] ≈ rate rtol=1e-12
    @test du[iv] ≈ -2rate rtol=1e-12
    @test all(u -> isapprox(u[iv] + 2u[ia], capacity; rtol=1e-8), sol.u)
    @test all(u -> isapprox(u[ig] + u[ia], gas_u0["A"] + 0.3capacity; rtol=1e-8), sol.u)
end

@testset "CT1: Cantera 3.2.0 ptcombust.yaml forward rates in mol/m²/s" begin
    R, temperature, pressure = 8.31446261815324, 900.0, 101325.0  # J/(mol K), K, Pa
    density, oxygen_mass = 2.7063e-5, 0.031998  # mol sites/m², kg/mol
    species = [
        SpeciesData(id=1, name="H2", elements=Dict("H"=>2), molecular_weight=0.002016),
        SpeciesData(id=2, name="O2", elements=Dict("O"=>2), molecular_weight=oxygen_mass),
        SpeciesData(id=3, name="AR", elements=Dict("Ar"=>1), molecular_weight=0.039948)
    ]
    gas = GasPhase(:gas, Mechanism(; species, reactions=ReactionData[]))
    H2, O2 = Gas(gas, :H2), Gas(gas, :O2)
    pt = SurfacePhase(:Pt, site_density=density)
    v = Vacancy(pt)
    Hs = Adsorbate(pt, :H, elements=Dict("H"=>1))
    Os = Adsorbate(pt, :O, elements=Dict("O"=>1))
    OHs = Adsorbate(pt, :OH, elements=Dict("O"=>1, "H"=>1))
    # The inert OH coverage fills the balance of the sites in this three-row subset.
    chem = Interface(:Pt_surf, adjacent=(gas,), surface=pt, species=[OHs], reactions=[
        InterfaceReaction(:row1, [H2=>1, v=>2], [Hs=>2],
            SurfaceMassAction(4.4579e10; b=0.5, length_unit=:cm, quantity_unit=:mol);
            orders=Dict(v=>1.0)),
        InterfaceReaction(:row2, [Hs=>2], [H2=>1, v=>2],
            SurfaceMassAction(3.7e21; Ea=67400.0, coverage_energy=Dict(Hs=>-6000.0),
                              length_unit=:cm, quantity_unit=:mol)),
        InterfaceReaction(:row5, [O2=>1, v=>2], [Os=>2], Sticking(O2, 0.023))
    ])
    area = 0.5
    model = couple(gas, [InterfaceInstance(:wall, chem, area_per_volume=area)]; checks=true)
    c = pressure / (R * temperature)
    gas_u0 = Dict("H2"=>0.1c, "O2"=>0.2c, "AR"=>0.7c)
    function initial_rates(vacancy)
        θ = Dict(Hs=>0.2, Os=>0.1, OHs=>0.7-vacancy)
        u0 = initial_state(model, gas_u0; coverages=Dict(:wall=>θ))
        prob = build_problem(model, u0, (0.0, 1e-9); temperature)
        h = diagnostics(model, prob.u0, 0.0; temperature, instance_id=:wall, gas=H2)
        o = diagnostics(model, prob.u0, 0.0; temperature, instance_id=:wall, gas=O2)
        j1 = only(s.j for s in h.steps if s.step_id == :row1)
        j2 = only(s.j for s in h.steps if s.step_id == :row2)
        j5 = only(o.steps).j
        # Independent SI expressions from cantera_reference.py.
        r1 = 4.4579e4 * sqrt(temperature) * (0.1c) * (density * vacancy)
        r2 = 3.7e17 * exp(-(67400 - 6000 * 0.2) / (R * temperature)) * (density * 0.2)^2
        r5 = 0.023 * sqrt(R * temperature / (2π * oxygen_mass)) * (0.2c) * vacancy^2
        @test j1 ≈ r1 rtol=1e-12
        @test j2 ≈ r2 rtol=1e-12
        @test j5 ≈ r5 rtol=1e-12
        du = initial_rhs(prob)
        @test du[state_index(extract_system(model), "H2")] ≈ area * (r2 - r1) rtol=1e-12
        @test du[state_index(extract_system(model), "O2")] ≈ -area * r5 rtol=1e-12
        @test du[state_index(model, :wall, v)] ≈ 2area * (r2 - r1 - r5) rtol=1e-12
        @test iszero(du[state_index(model, :wall, OHs)])
        return (j1, j2, j5)
    end
    high, low = initial_rates(0.5), initial_rates(0.25)
    @test all(isapprox.(low ./ high, (0.5, 1.0, 0.25); rtol=1e-12))
    # Cantera printed these rates to 12 significant digits in cantera_reference.txt.
    @test round.(high; sigdigits=12) == (24.5040255498, 1559.33936924, 3.0041717253)
    @test round.(low; sigdigits=12) == (12.2520127749, 1559.33936924, 0.751042931325)
end

@testset "Two aerosol sizes share a closed gas reservoir" begin
    (; model, sol, As, Bs, v) = aerosol()
    ids = (:fine, :coarse)
    for (id, radius, count) in ((:fine, 100e-9, 1e11), (:coarse, 500e-9, 2e9))
        ia, ib, iv = (state_index(model, id, ref) for ref in (As, Bs, v))
        capacity = 4π * radius^2 * count * Γ
        @test all(u -> isapprox(u[ia] + u[ib] + u[iv], capacity; rtol=1e-8), sol.u)
        @test sol[ia, end] > 0 && sol[ib, end] > 0
    end
    iab = state_index(extract_system(model), "AB")
    @test sol[iab, end] > 0
    for (gas, ref) in (("A", As), ("B", Bs))
        ig = state_index(extract_system(model), gas)
        il, ir = (state_index(model, id, ref) for id in ids)
        total(u) = u[ig] + u[iab] + u[il] + u[ir]
        @test all(u -> isapprox(total(u), total(first(sol.u)); rtol=1e-8), sol.u)
    end
end

end
