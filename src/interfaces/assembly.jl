struct InterfaceSystem{S}
    sys::S
    air::GasPhase
    instances::Vector{InterfaceInstance}
    indices::Dict{Tuple{Symbol,LocalRef},Int}
end

extract_system(model::InterfaceSystem) = model.sys
state_index(model::InterfaceSystem, id::Symbol, ref::LocalRef) = model.indices[id, ref]

function _needs_temperature(mech, instances)
    any(rx -> rx.reverse_policy isa ExplicitReverse && needs_T(rx.reverse_policy.rate),
        mech.reactions) && return true
    return any(needs_T(rx.law) for inst in instances for rx in inst.interface.reactions)
end

function _name(parts...)
    return Symbol("ifc_", join((string(sizeof(String(p)), "_", p) for p in parts), "_"))
end

_state_name(inst, ref::Inventory) = _name(:inventory, inst.id, inst.interface.id, ref.id)
_state_name(inst, ref::SurfaceRef) = _name(:surface, inst.id, ref.phase.id, _id(ref))

function couple(air::GasPhase, instances; mode=:kinetic, checks=true)
    mech = air.mech
    isempty(instances) && return ChemPhaseSystem(mech; config=convenience_config(mode), checks)
    mode === :kinetic || throw(ArgumentError("coupled interfaces require mode=:kinetic (eos=:off)"))
    ChemMechSim._needs_P(mech) && throw(ArgumentError("coupled interfaces cannot supply EOS pressure"))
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
    plan = collect(InterfaceInstance, instances)
    sys = ChemMechSim._lower_to_mtk(mech, convenience_config(mode), checks, plan)
    rows = Dict(getname(s) => i for (i, s) in enumerate(unknowns(sys)))
    indices = Dict{Tuple{Symbol,LocalRef},Int}()
    for inst in plan, ref in inst.interface.refs
        ref isa LocalRef || continue
        indices[inst.id, ref] = rows[_state_name(inst, ref)]
    end
    return InterfaceSystem(sys, air, plan, indices)
end

function _progress(inst, c, T, symbolic)
    chem = inst.interface
    prefix = symbolic ? _name(:geometry, inst.id) : nothing
    area = _parameter(prefix, :area, inst.area_per_volume, u"m^-1")
    density = chem.surface === nothing ? nothing :
        _parameter(prefix, :density, chem.surface.site_density, u"mol/m^2")
    label(rx) = symbolic ? _name(:rate, inst.id, rx.source_id, rx.id) : nothing
    factors = Dict{GasRef,eltype(values(c))}()
    if inst.film !== nothing
        kg = _parameter(prefix, :film, inst.film.speed, u"m/s")
        for rx in chem.reactions
            gas = rx.law.gas
            factors[gas] = get(factors, gas, 0.0) + _speed(rx.law, T, label(rx))
        end
        for (gas, U) in factors
            factors[gas] = kg / (kg + U)
        end
    end
    return map(chem.reactions) do rx
        f = inst.film === nothing ? 1.0 : factors[rx.law.gas]
        view = RateView(c, T, area, density, f, rx.reactants, label(rx))
        if rate_basis(rx.law) === :area
            j = iszero(inst.area_per_volume) ? 0.0 : evaluate(rx.law, view)
            return (; rx, j, R=area * j)
        end
        return (; rx, j=missing, R=evaluate(rx.law, view))
    end
end

function _add_sources!(eqs, instances, mech, cvar, T)
    t = ModelingToolkit.t
    D = ModelingToolkit.D
    gas_rhs = Dict{Int,Num}()
    for inst in instances
        c = Dict{SpeciesRef,Num}()
        for ref in inst.interface.refs
            c[ref] = if ref isa Gas
                cvar[ref.species.id]
            elseif ref isa Bath
                rate_param(_name(:bath, inst.id, ref.id), ref.concentration, ChemUnits.conc)
            else
                name = _state_name(inst, ref)
                ChemMechSim._attach_unit(only(@variables ($(name))(t)), ChemUnits.conc)
            end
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
            ref isa LocalRef && push!(eqs, D(c[ref]) ~ get(rhs, ref, 0.0))
        end
    end
    for (i, sp) in enumerate(mech.species)
        haskey(gas_rhs, sp.id) || continue
        eqs[i] = eqs[i].lhs ~ eqs[i].rhs + gas_rhs[sp.id]
    end
end
