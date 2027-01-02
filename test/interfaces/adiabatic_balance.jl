module AdiabaticBalanceTests

using Test
using ChemMechSim
using ChemMechSim.Interfaces
using OrdinaryDiffEq: Tsit5
using SciMLBase: successful_retcode

const T0 = 600.0
const A0 = 0.5
const AREA = 4.0
const DENSITY = 0.025

function isomer(id, name, cp, slope, offset)
    coeffs = (cp, slope, 0.0, 0.0, 0.0, offset, 0.0)
    thermo = NASA7(coeffs, coeffs, 200.0, 1000.0, 3500.0)
    return SpeciesData(; id, name, thermo, molecular_weight=0.028, elements=Dict("X"=>1))
end

function catalyst()
    species = [isomer(10, "A", 3.0, 1e-3, 500.0),
               isomer(20, "B", 4.0, 0.0, -1500.0),
               isomer(30, "C", 3.5, 0.0, -1750.0)]
    old = ReactionData(reactants=Dict(10=>1.0), products=Dict(30=>1.0),
                       kinetics=ElementaryArrhenius(10.0, 0, 0))
    active = ReactionData(reactants=Dict(10=>1.0), products=Dict(20=>1.0),
                          kinetics=ElementaryArrhenius(2.0, 0, 600R_SI))
    air = GasPhase(:air, Mechanism(; species, reactions=[old, active], gas_constant=R_SI))
    A, C = Gas(air, :A), Gas(air, :C)
    surface = SurfacePhase(:solid, site_density=DENSITY)
    free = Vacancy(surface)
    bound = Adsorbate(surface, :bound, composition_of=A)
    capture = InterfaceReaction(:capture, [A=>1, free=>1], [bound=>1],
                                SurfaceMassAction(40.0, Ea=900R_SI), source_id=:catalysis)
    release = InterfaceReaction(:release, [bound=>1], [C=>1, free=>1],
                                Desorption(4.0), source_id=:catalysis)
    chem = Interface(:convert; adjacent=(air,), surface, reactions=[capture, release])
    return (; air, A, bound, chem)
end

gas_energy(a, b, c, T) = R_SI * (a * (2T + 5e-4*T^2 + 500) +
                                  b * (3T - 1500) + c * (2.5T - 1750))
heat_capacity(a, b, c, T) = R_SI * (a * (2 + 1e-3*T) + 3b + 2.5c)

function check_balance(fixture, site_balance, ids, V)
    (; air, A, bound, chem) = fixture
    walls = [InterfaceInstance(id, chem; area_per_volume=AREA/length(ids)) for id in ids]
    model = couple(air, walls; energy=:adiabatic, site_balance, checks=true, volume=V, reference_volume=V,
                   replaces=Dict(1=>:catalysis))
    u0 = initial_state(model, Dict("A"=>A0, "B"=>0.0, "C"=>0.0))
    sol = simulate(model, (0.0, 1.0); u0, temperature=T0, solver=Tsit5(),
                   saveat=0.05, reltol=1e-10, abstol=1e-13)
    @test successful_retcode(sol)
    @test sol.t == 0.0:0.05:1.0
    ia, ib, ic, iT = state_index.(Ref(extract_system(model)), ("A", "B", "C", "T"))
    a, b, c = (concentration(sol,name;phase=:air) for name in (:A,:B,:C))
    T = sol[iT, :]
    @test amount(sol,:A) ≈ a .* V
    @test first(amount(sol,:A)) == A0*V
    @test T[end] > T0
    @test b[end] > 0 && c[end] > 0

    U0 = gas_energy(A0, 0.0, 0.0, T0)
    Cv0 = heat_capacity(A0, 0.0, 0.0, T0)
    energy_error = maximum(abs, gas_energy.(a, b, c, T) .- U0) / (Cv0 * T0)
    @test energy_error <= 1e-8
    capacity = AREA * DENSITY / length(ids)
    total = a + b + c
    site_error = 0.0
    for id in ids
        occupied = sol[state_index(model, id, bound), :] ./ V
        @test coverage(sol,:bound;instance=id) ≈ occupied ./ capacity
        @test amount(sol,:bound;instance=id) ≈ V .* occupied
        @test inventory(sol,:vacancy;instance=id) ≈
            [vacancy_concentration(model, id, u) for u in sol.u]
        @test concentration(sol,:bound;instance=id) ≈ occupied ./ (AREA/length(ids))
        vacant = [vacancy_concentration(model, id, u) for u in sol.u]
        site_error = max(site_error, maximum(abs, (occupied + vacant) .- capacity) / capacity)
        total .+= occupied
    end
    element_error = maximum(abs, total .- A0) / A0
    @test site_error <= 1e-8
    @test element_error <= 1e-8

    for j in (firstindex(sol.t), lastindex(sol.t))
        u, t = sol.u[j], sol.t[j]
        du = similar(u)
        sol.prob.f(du, u, sol.prob.p, t)
        occupied = sum(u[state_index(model, id, bound)] for id in ids) / V
        capture = 40 * exp(-900/T[j]) * a[j] * (AREA * DENSITY - occupied)
        gas_rate = 2 * exp(-600/T[j]) * a[j]
        d = diagnostics(model, u, t; source_id=:catalysis, gas=A)
        @test d.net ≈ capture rtol=1e-12
        @test du[ia] ≈ -V*(capture + gas_rate) rtol=1e-12
        @test du[ib] ≈ V*gas_rate rtol=1e-12
        @test du[ic] ≈ V*4 * occupied rtol=1e-12
        power = gas_energy(-(capture + gas_rate), gas_rate, 4 * occupied, T[j])
        @test du[iT] ≈ -power / heat_capacity(a[j], b[j], c[j], T[j]) rtol=1e-12
    end
    return (; gas=hcat(a, b, c), T, energy_error, site_error, element_error)
end

@testset "C12: adiabatic gas and catalytic conversion share one energy balance" begin
    fixture = catalyst()
    whole = check_balance(fixture, :explicit, (:wall,), 1.)
    for V in (0.001,0.002,1.), (mode, ids) in ((:explicit, (:wall,)), (:explicit, (:left, :right)), (:eliminate, (:wall,)),
                        (:eliminate, (:left, :right)))
        other = check_balance(fixture, mode, ids, V)
        @test maximum(abs, other.T - whole.T) / T0 <= 1e-6
        @test all(isapprox.(other.gas, whole.gas; rtol=1e-6, atol=1e-13))
    end
end

end
