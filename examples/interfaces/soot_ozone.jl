module SootOzone

using ChemMechSim
using ChemMechSim.Interfaces
using OrdinaryDiffEq: Rodas5P
using SciMLBase: successful_retcode

# Shiraiwa et al. (2009), Table 5 and §§3.1.1, 4.1. doi:10.5194/acp-9-9571-2009
const T = 298.0
const RT = 8.31446261815324 * T
const OZONE = (mass=0.048, sticking=1e-3, residence=10.0)
const WATER = (mass=0.018, sticking=4e-4, residence=1e-4)
const SITES = 1 / (0.17e-18 * ChemMechSim.N_AVOGADRO)    # mol sites/m²
const LOADING = 1e18 / ChemMechSim.N_AVOGADRO           # mol BaP/m²
const K = 2.7e-17 * 1e-4 * ChemMechSim.N_AVOGADRO       # m²/(mol s)
const BAP = Inventory(:BaP, elements=Dict("C"=>20, "H"=>12))
const CONVERTED = Inventory(:converted, elements=Dict())
const REASON = "SLR1 counts one BaP conversion per ozone consumed. Products are unresolved."

function explicit_steps(o3, water, area)
    surface = SurfacePhase(:soot, site_density=SITES)
    v = Vacancy(surface)
    os = Adsorbate(surface, :O3, composition_of=o3)
    ws = Adsorbate(surface, :H2O, composition_of=water)
    families = Dict(:BaP=>Dict(BAP=>1, CONVERTED=>1, os=>0, v=>0),
                    :ozone=>Dict(BAP=>0, CONVERTED=>1, os=>1, v=>0))
    # Both reactant stocks are per volume, so a k Γ_O3 Γ_BaP = (k/a) x_O3 x_BaP.
    oxidation = Coefficient(K / area, Dict(os=>1, BAP=>1))
    reactions = [
        InterfaceReaction(:adsorb_o3, [o3=>1, v=>1], [os=>1], Sticking(o3, OZONE.sticking),
                          path_id=:ozone_on_soot),
        InterfaceReaction(:desorb_o3, [os=>1], [o3=>1, v=>1], Desorption(1 / OZONE.residence)),
        InterfaceReaction(:adsorb_water, [water=>1, v=>1], [ws=>1], Sticking(water, WATER.sticking)),
        InterfaceReaction(:desorb_water, [ws=>1], [water=>1, v=>1], Desorption(1 / WATER.residence)),
        InterfaceReaction(:SLR1, [os=>1, BAP=>1], [v=>1, CONVERTED=>1], oxidation;
                          balance=:lumped, families, reason=REASON)
    ]
    return (; surface, reactions, os, ws)
end

function equilibrium_steps(o3::Bath, water::Bath)
    loading(gas, c) = gas.sticking * sqrt(RT / (2π * gas.mass)) * c * gas.residence / SITES
    x = loading(OZONE, o3.concentration)
    y = loading(WATER, water.concentration)
    θ = x / (1 + x + y)
    families = Dict(:BaP=>Dict(BAP=>1, CONVERTED=>1, o3=>0),
                    :ozone=>Dict(BAP=>0, CONVERTED=>1, o3=>1))
    net = InterfaceReaction(:equilibrium, [o3=>1, BAP=>1], [CONVERTED=>1],
                            Coefficient(K * SITES * θ, Dict(BAP=>1));
                            path_id=:ozone_on_soot, balance=:lumped, families, reason=REASON)
    return (; surface=nothing, reactions=[net], os=nothing, ws=nothing)
end

"""Expose soot at 298 K. Supply RH as a fraction, area in m²/m³ and duration in seconds."""
function expose(; ozone_ppb=100.0, rh=0.0, area=1e-3, duration=600.0,
                boundary=:bath, kinetics=:explicit)
    isfinite(ozone_ppb) && ozone_ppb >= 0 || throw(ArgumentError("invalid ozone_ppb"))
    0 <= rh <= 1 || throw(ArgumentError("rh must be a fraction in [0, 1]"))
    isfinite(area) && area > 0 || throw(ArgumentError("area must be finite and positive"))
    isfinite(duration) && duration > 0 || throw(ArgumentError("duration must be finite and positive"))
    boundary in (:bath, :closed) || throw(ArgumentError("expected :bath or :closed"))
    kinetics in (:explicit, :equilibrium) || throw(ArgumentError("expected :explicit or :equilibrium"))
    kinetics === :equilibrium && boundary !== :bath &&
        throw(ArgumentError("fixed equilibrium coverage requires a constant bath"))

    species = [
        SpeciesData(id=1, name="O3", elements=Dict("O"=>3), molecular_weight=OZONE.mass),
        SpeciesData(id=2, name="H2O", elements=Dict("H"=>2, "O"=>1), molecular_weight=WATER.mass)
    ]
    air = GasPhase(:air, Mechanism(; species, reactions=ReactionData[]))
    c₀ = Dict("O3"=>101300.0 * ozone_ppb * 1e-9 / RT, "H2O"=>3150.0 * rh / RT)
    o3, water = Gas(air, :O3), Gas(air, :H2O)
    if boundary === :bath
        o3 = Bath(:ozone, composition_of=o3, concentration=c₀["O3"])
        water = Bath(:water, composition_of=water, concentration=c₀["H2O"])
        adjacent = (air, o3, water)
    else
        adjacent = (air,)
    end
    steps = kinetics === :explicit ? explicit_steps(o3, water, area) : equilibrium_steps(o3, water)
    chemistry = Interface(:soot; adjacent, steps.surface, steps.reactions)
    soot = InterfaceInstance(:soot, chemistry, area_per_volume=area)
    model = couple(air, [soot]; checks=true)
    stock = area * LOADING
    u0 = initial_state(model, c₀; inventories=Dict(:soot=>Dict(BAP=>stock)))
    sol = simulate(model, (0.0, Float64(duration)); u0, temperature=T, solver=Rodas5P(),
                   reltol=1e-9, abstol=1e-12 * stock)
    successful_retcode(sol) || error("Soot integration failed with $(sol.retcode)")
    return (; model, sol, o3, water, steps, stock, area,
            bap=state_index(model, :soot, BAP), converted=state_index(model, :soot, CONVERTED))
end

"""Time in seconds to 50% remaining BaP, or missing if the exposure ended sooner."""
function half_life(run)
    (; sol, stock, bap) = run
    half = stock * state_layout(run.model).reference_volume / 2
    sol.u[end][bap] > half && return missing
    lo, hi = first(sol.t), last(sol.t)
    for _ in 1:50
        mid = (lo + hi) / 2
        if sol(mid; idxs=bap) > half
            lo = mid
        else
            hi = mid
        end
    end
    return (lo + hi) / 2
end

"""Net ozone uptake and chemical conversion are separate rates in mol/(m³ s)."""
function sample(run, t)
    (; model, sol, o3, steps) = run
    first(sol.t) <= t <= last(sol.t) || throw(ArgumentError("time outside the exposure"))
    u = sol(t)
    d = diagnostics(model, u, t; instance_id=:soot, gas=o3, temperature=T)
    du = similar(u)
    sol.prob.f(du, u, sol.prob.p, t)
    Vref = state_layout(model).reference_volume
    return (; remaining=u[run.bap] / (run.stock * Vref), oxidation=du[run.converted] / Vref,
            uptake=d.net, d.gamma_net, theta_o3=get(d.coverages, steps.os, missing),
            theta_h2o=get(d.coverages, steps.ws, missing))
end

function main()
    println("kinetics,boundary,ozone_ppb,rh,area_m_inv,half_s,theta_o3_60,theta_h2o_60,",
            "remaining_60,remaining_600,gamma_net_60,gamma_net_600")
    for (kinetics, boundary, ppb, rh, area) in (
        (:equilibrium, :bath, 100, 0.0, 0.001),
        (:explicit, :bath, 100, 0.0, 0.001),
        (:explicit, :bath, 100, 0.25, 0.001),
        (:explicit, :bath, 30, 0.25, 0.001),
        (:explicit, :bath, 1000, 0.0, 0.001),
        (:explicit, :bath, 10000, 0.0, 0.001),
        (:explicit, :bath, 100000, 0.0, 0.001),
        (:explicit, :closed, 100, 0.25, 0.1),
        (:explicit, :closed, 100, 0.0, 0.001))
        run = expose(; kinetics, boundary, ozone_ppb=ppb, rh, area)
        early, late = sample(run, 60.0), sample(run, 600.0)
        println(join((kinetics, boundary, ppb, rh, area, half_life(run), early.theta_o3,
                      early.theta_h2o, early.remaining, late.remaining, early.gamma_net,
                      late.gamma_net), ','))
    end
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    SootOzone.main()
end
