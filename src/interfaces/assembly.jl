struct InterfaceSystem{S}
    sys::S
    air::GasPhase
    instances::Vector{InterfaceInstance}
    indices::Dict{Tuple{Symbol,LocalRef},Int}
    replaced::Dict{Int,Symbol}
    site_balance::Symbol
end

# Preserve the original positional construction of explicit systems.
InterfaceSystem(sys, air, instances, indices, replaced) =
    InterfaceSystem(sys, air, instances, indices, replaced, :explicit)

extract_system(model::InterfaceSystem) = model.sys
function state_index(model::InterfaceSystem, id::Symbol, ref::LocalRef)
    if ref isa Vacancy && model.site_balance === :eliminate
        throw(ArgumentError("vacancy is derived, use vacancy_concentration(model, id, u)"))
    end
    return model.indices[id, ref]
end

"Return free sites in mol/m³ for an explicit or a reduced fixed site pool."
function vacancy_concentration(model::InterfaceSystem, id::Symbol, u)
    inst = only(i for i in model.instances if i.id === id)
    surface = inst.interface.surface
    isnothing(surface) && throw(ArgumentError("$id has no site pool"))
    model.site_balance === :explicit && return u[state_index(model, id, Vacancy(surface))]
    return _capacity(inst) - sum(r.sites * u[state_index(model, id, r)]
        for r in inst.interface.refs if r isa Adsorbate; init=0.0)
end

function _needs_temperature(mech, plan)
    for (j, rx) in enumerate(mech.reactions)
        haskey(plan.replaced, j) && continue
        rev = rx.reverse_policy
        (needs_T(rx.kinetics) || ChemMechSim._reverse_needs_T(rev) ||
         (rev isa ExplicitReverse && needs_T(rev.rate))) && return true
    end
    return any(needs_T(rx.law) for inst in plan.instances for rx in inst.interface.reactions)
end

function _name(parts...)
    return Symbol("ifc_", join((string(sizeof(String(p)), "_", p) for p in parts), "_"))
end

_state_name(inst, ref::Inventory) = _name(:inventory, inst.id, inst.interface.id, ref.id)
_state_name(inst, ref::SurfaceRef) = _name(:surface, inst.id, ref.phase.id, _id(ref))

"""
    couple(air, instances; site_balance=:explicit, ...)

Keep the original state layout with `:explicit`. For fixed site pools, `:eliminate`
derives vacancy from the weighted adsorbate inventories in each instance.
"""
function couple(air::GasPhase, instances; mode=:kinetic, checks=true, replaces=Dict{Int,Symbol}(),
                site_balance=:explicit)
    site_balance in (:explicit, :eliminate) ||
        throw(ArgumentError("site_balance must be :explicit or :eliminate"))
    mech = air.mech
    isempty(instances) && isempty(replaces) &&
        return ChemPhaseSystem(mech; config=convenience_config(mode), checks)
    mode === :kinetic || throw(ArgumentError("coupled interfaces require mode=:kinetic (eos=:off)"))
    replaced = Dict{Int,Symbol}()
    for (j, source) in replaces
        j in eachindex(mech.reactions) && !haskey(replaced, j) && !(source in values(replaced)) ||
            throw(ArgumentError("invalid or duplicate replacement for gas row $j and source $source"))
        any(rx.source_id === source for inst in instances for rx in inst.interface.reactions) ||
            throw(ArgumentError("missing interface steps for gas row $j and source $source"))
        replaced[j] = source
    end
    for (j, rx) in enumerate(mech.reactions)
        haskey(replaced, j) && continue
        rev = rx.reverse_policy
        (ChemMechSim.needs_P(rx.kinetics) ||
         (rev isa ExplicitReverse && ChemMechSim.needs_P(rev.rate))) &&
            throw(ArgumentError("coupled interfaces cannot supply EOS pressure for gas row $j"))
    end
    allunique(inst.id for inst in instances) || throw(ArgumentError("duplicate interface instance id"))
    all(inst -> inst.interface.air === air, instances) ||
        throw(ArgumentError("all instances must share the supplied gas phase"))
    allunique(sp.id for sp in mech.species) && allunique(sp.name for sp in mech.species) ||
        throw(ArgumentError("gas species need unique ids and names"))
    for sp in mech.species
        if sp.name in ("T", "P") || startswith(sp.name, "M_eff_") || startswith(sp.name, "ifc_")
            throw(ArgumentError("gas species $(sp.name) conflicts with a reserved symbol"))
        end
    end
    charges = Dict{Int,Int}()
    for inst in instances, ref in inst.interface.refs
        ref isa GasRef || continue
        gas = ref isa Bath ? ref.gas : ref
        get!(charges, gas.species.id, gas.charge) == gas.charge ||
            throw(ArgumentError("inconsistent charge for gas $(_id(gas))"))
    end
    plan = (; instances=collect(InterfaceInstance, instances), replaced, site_balance)
    sys = ChemMechSim._lower_to_mtk(mech, convenience_config(mode), checks, plan)
    rows = Dict(getname(s) => i for (i, s) in enumerate(unknowns(sys)))
    indices = Dict{Tuple{Symbol,LocalRef},Int}()
    for inst in plan.instances, ref in inst.interface.refs
        ref isa LocalRef || continue
        site_balance === :eliminate && ref isa Vacancy && continue
        indices[inst.id, ref] = rows[_state_name(inst, ref)]
    end
    return InterfaceSystem(sys, air, plan.instances, indices, replaced, site_balance)
end

_geometry_name(inst) = _name(:geometry, inst.id)
_rate_name(inst, rx) = _name(:rate, inst.id, rx.source_id, rx.id)

"Name of a compiled geometry or rate parameter for a host refresh."
function interface_parameter(inst::InterfaceInstance, field::Symbol; step_id=nothing)
    prefix = if isnothing(step_id)
        _geometry_name(inst)
    else
        _rate_name(inst, only(rx for rx in inst.interface.reactions if rx.id === step_id))
    end
    return Symbol(prefix, "_", field)
end

function _progress(inst, c, T, symbolic, inputs=nothing)
    chem = inst.interface
    bind(key) = symbolic ? key : isnothing(inputs) ? nothing : key => inputs
    prefix = bind(_geometry_name(inst))
    area = _parameter(prefix, :area, inst.area_per_volume, u"m^-1")
    density = chem.surface === nothing ? nothing :
        _parameter(prefix, :density, chem.surface.site_density, u"mol/m^2")
    label(rx) = bind(_rate_name(inst, rx))
    factors = Dict{GasRef,eltype(values(c))}()
    if inst.film !== nothing
        kg = _parameter(prefix, :film, inst.film.speed, u"m/s")
        for rx in chem.reactions
            gas = rx.law.gas
            factors[gas] = get(factors, gas, 0.0) + _weight(rx) * _speed(rx.law, T, label(rx))
        end
        for (gas, U) in factors
            factors[gas] = kg / (kg + U)
        end
    end
    return map(chem.reactions) do rx
        f = inst.film === nothing ? 1.0 : factors[rx.law.gas]
        view = RateView(c, T, area, density, f, rx.reactants, rx.orders, label(rx))
        if rate_basis(rx.law) === :area
            j = !symbolic && iszero(area) ? 0.0 : _weight(rx) * evaluate(rx.law, view)
            return (; rx, view, j, R=area * j)
        end
        return (; rx, view, j=missing, R=evaluate(rx.law, view))
    end
end

function _add_sources!(eqs, plan, mech, cvar, T)
    t = ModelingToolkit.t
    D = ModelingToolkit.D
    gas_rhs = Dict{Int,Num}()
    for inst in plan.instances
        reduced = plan.site_balance === :eliminate && inst.interface.surface !== nothing
        c = Dict{SpeciesRef,Num}()
        for ref in inst.interface.refs
            reduced && ref isa Vacancy && continue
            c[ref] = if ref isa Gas
                cvar[ref.species.id]
            elseif ref isa Bath
                rate_param(_name(:bath, inst.id, ref.id), ref.concentration, ChemUnits.conc)
            else
                name = _state_name(inst, ref)
                ChemMechSim._attach_unit(only(@variables ($(name))(t)), ChemUnits.conc)
            end
        end
        if reduced
            # Use the same geometry parameters as the rate laws. Guard trial
            # stages outside the domain before taking fractional vacancy powers.
            prefix = _geometry_name(inst)
            surface = inst.interface.surface
            capacity = _parameter(prefix, :area, inst.area_per_volume, u"m^-1") *
                       _parameter(prefix, :density, surface.site_density, u"mol/m^2")
            ads = [r for r in inst.interface.refs if r isa Adsorbate]
            free = if isempty(ads)
                capacity
            else
                occupied = sum(r.sites * c[r] for r in ads)
                max(capacity, occupied) - occupied
            end
            c[Vacancy(surface)] = free
        end
        rhs = Dict{LocalRef,Num}()
        for step in _progress(inst, c, T, true), (ref, ν) in step.rx.net
            if ref isa Gas
                id = ref.species.id
                gas_rhs[id] = get(gas_rhs, id, 0.0) + ν * step.R
            elseif ref isa LocalRef
                rhs[ref] = get(rhs, ref, 0.0) + ν * step.R
            end
        end
        for ref in inst.interface.refs
            reduced && ref isa Vacancy && continue
            ref isa LocalRef && push!(eqs, D(c[ref]) ~ get(rhs, ref, 0.0))
        end
    end
    for (i, sp) in enumerate(mech.species)
        haskey(gas_rhs, sp.id) || continue
        eqs[i] = eqs[i].lhs ~ eqs[i].rhs + gas_rhs[sp.id]
    end
end
