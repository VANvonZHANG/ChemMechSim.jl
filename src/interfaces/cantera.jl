using ModelingToolkit: Symbolics, @register_symbolic
using DynamicQuantities: Quantity

"One surface reaction, with both directions evaluated at the same state."
struct SurfaceArrhenius <: InterfaceRate
    row::ChemMechSim.SurfaceReaction
    refs::Dict{ChemMechSim.PhaseSpecies,SpeciesRef}
    mech::Mechanism
    surface::ChemMechSim.SurfaceDefinition
end

rate_basis(::SurfaceArrhenius) = :area
function dependencies(law::SurfaceArrhenius)
    row = law.row
    keys_used = union(keys(row.orders), keys(row.coverage))
    row.reversible && union!(keys_used, keys(row.products))
    return [law.refs[key] for key in keys_used]
end

_bound_side(refs, side) = Dict{SpeciesRef,Float64}(refs[k] => n for (k, n) in side)
_reaction_orders(id, law::SurfaceArrhenius, lhs, ::Nothing) = _bound_side(law.refs, law.row.orders)

function _bind_surface(air::GasPhase, def::ChemMechSim.SurfaceDefinition)
    mech = air.mech
    phase = SurfacePhase(Symbol(def.id); site_density=def.site_density, definition=def)
    refs = Dict{ChemMechSim.PhaseSpecies,SpeciesRef}()
    sites = SurfaceRef[]
    for sp in def.species
        site = sp.id == def.vacancy ? Vacancy(phase) :
            Adsorbate(phase, Symbol(sp.name); sites=def.sites[sp.id], elements=sp.elements,
                      charge=-get(sp.elements, "E", 0))
        refs[def.id, sp.id] = site
        push!(sites, site)
    end
    steps = InterfaceReaction[]
    for (j, row) in enumerate(def.reactions)
        for key in Iterators.flatten((keys(row.orders), keys(row.products), keys(row.reactants)))
            haskey(refs, key) && continue
            first(key) == mech.gas_id || throw(ArgumentError("$(row.source.id) unknown surface species $key"))
            sp = ChemMechSim.species_by_id(mech, last(key))
            refs[key] = Gas(air, sp.name; charge=-get(sp.elements, "E", 0))
        end
        law = SurfaceArrhenius(row, refs, mech, def)
        lhs, rhs = _bound_side(refs, row.reactants), _bound_side(refs, row.products)
        push!(steps, InterfaceReaction(Symbol("row", j), lhs, rhs, law; source_id=Symbol(row.source.id)))
    end
    return Interface(phase.id; adjacent=(air,), surface=phase, species=sites, reactions=steps)
end

function _checked_sticking(s::Real, index::Int)
    isfinite(s) && 0 <= s <= 1 ||
        throw(DomainError(s, "surface row $index sticking-coefficient must be in [0, 1] before Motz-Wise"))
    return s
end
_checked_sticking(s::Quantity, index) = s
@register_symbolic _checked_sticking(s, index::Int)

# Arbitrary powers use numerical SI concentrations. The MTK equations retain the
# units of the solution variables and of the resulting area flux.
_si_scale(x::Num, name, unit) = rate_param(name, 1.0, unit)
_si_scale(x, name, unit) = 1.0
_site_scale(view) = _si_scale(view.site_density, :ifc_mol_per_m2, u"mol/m^2")
_activity(view, ref::SurfaceRef) = surface_density(view, ref) / _site_scale(view)
_activity(view, ref::Gas) = view[ref] / _si_scale(view[ref], :ifc_mol_per_m3, ChemUnits.conc)

function _surface_power(x::Real, n::Real)
    return x > 0 ? x^n : zero(x)
end
_surface_power(x::Quantity, n) = x
@register_symbolic _surface_power(x, n::Real)

function _surface_product(law, view, powers)
    value = 1.0
    for (key, n) in powers
        iszero(n) && continue
        x = _activity(view, law.refs[key])
        value *= isinteger(n) && n > 0 ? x^Int(n) : _surface_power(x, n)
    end
    return value
end

function _surface_coefficient(law, view, T, density)
    row, mech = law.row, law.mech
    barrier = row.Ea
    shift = 0.0
    for (key, (a, m, E)) in row.coverage
        θ = coverage(view, law.refs[key])
        shift += log(10.0) * a * θ
        # Cantera 3.2 applies Tiny to the logarithm only, including at zero coverage.
        iszero(m) || (shift += m * log(max(θ, 1e-20)))
        barrier += θ * (E[1] + θ * (E[2] + θ * (E[3] + θ * E[4])))
    end
    A = rate_parameter(view, :A, row.A, u"1")
    k = A * T^row.b * exp(shift - barrier / (mech.gas_constant * T))
    isnothing(row.sticking) && return k, missing
    s = _checked_sticking(k, row.source.index)
    effective = row.motz_wise ? s / (1 - 0.5s) : s
    incident = law.refs[row.sticking]
    kf = effective * sqrt(mech.gas_constant * T / (2π * _mass(incident)))
    # Only non-incident reactants are scaled by Cantera at phase creation.
    # Powers outside that conversion still use Cantera's kmol basis.
    for (key, n) in row.orders
        ref = law.refs[key]
        if key == row.sticking || !haskey(row.reactants, key)
            kf *= 1000.0^((key == row.sticking ? 1 : 0) - n)
        elseif ref isa SurfaceRef
            kf *= (_sites(ref) / density)^n
        else
            T0 = get(mech.gas_state, "T", 298.15)
            P0 = get(mech.gas_state, "P", 101325.0)
            kf *= (mech.gas_constant * T0 / P0)^n
        end
    end
    return kf, s
end

function _surface_equilibrium(law, T, density)
    gas = law.mech.reference_pressure / (law.mech.gas_constant * T)
    delta, scale = 0.0, 1.0
    for (sign, side) in ((-1, law.row.reactants), (1, law.row.products))
        for (key, ν) in side
            ref = law.refs[key]
            sp = ref isa Gas ? ref.species : law.surface.species[last(key)]
            isnothing(sp.thermo) && throw(ArgumentError("$(law.row.source.id) reverse rate requires thermo for $(sp.name)"))
            standard = ref isa Gas ? gas : density / _sites(ref)
            delta += sign * ν * ChemMechSim.g_over_RT(sp.thermo, T)
            scale *= standard^(sign * ν)
        end
    end
    return exp(-delta) * scale
end

function _surface_terms(law::SurfaceArrhenius, view)
    row = law.row
    T = view.temperature / _si_scale(view.temperature, :ifc_kelvin, u"K")
    density = view.site_density / _site_scale(view)
    kf, sticking = _surface_coefficient(law, view, T, density)
    forward = kf * _surface_product(law, view, row.orders)
    Kc = row.reversible ? _surface_equilibrium(law, T, density) : missing
    kr = row.reversible ? kf / Kc : 0.0
    reverse = row.reversible ? kr * _surface_product(law, view, row.products) : 0.0
    return (; row.source, kf, kr, Kc, forward, reverse, net=forward-reverse, sticking)
end

evaluate(law::SurfaceArrhenius, view) =
    _surface_terms(law, view).net * _si_scale(view.temperature, :ifc_flux, u"mol/m^2/s")
