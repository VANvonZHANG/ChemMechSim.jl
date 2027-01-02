struct _BulkSystem{S}
    sys::S
    mech::Mechanism
    instances::Vector{_BulkInstance}
    consistency::Symbol
    forward_params::Dict{Tuple{Symbol,Int},Symbol}
end

const _BulkBatch = BatchReactor{<:_BulkSystem}
extract_system(model::_BulkSystem) = model.sys
Base.show(io::IO, r::_BulkBatch) =
    print(io, "BatchReactor(:$(r.name), isothermal, instances=$(length(r.phase.instances)))")

function _install_bulks(m, gas, bulks; name, checks, volume, reference_volume, eos, constraint, total_volume, consistency)
    if ismissing(gas)
        gas = isnothing(m.gas_id) ? nothing : (phase=m.gas_id,)
    end
    if isnothing(bulks)
        bulks = [(phase=p.id,) for p in m.bulks]
    end
    instances = bulk_instances(m; gas, bulks)
    isnothing(gas) && eos === :ideal_gas &&
        throw(ArgumentError("eos=:ideal_gas requires a gas instance"))
    for inst in instances
        def = _definition(m, inst.phase)
        isempty(def.species) && throw(ArgumentError("$(inst.id) has no species"))
        _check_bulk_network(m,def)
        _check_bulk_fields(inst, def)
    end
    geom = _bulk_geometry(m, instances, volume, reference_volume, total_volume, constraint)
    model = _lower_bulks(m, instances, geom, checks, consistency)
    return BatchReactor(model, name)
end

function _observe!(obs,name,expr,unit)
    t = ModelingToolkit.t
    v = _attach_unit(only(@variables ($(name))(t)),unit)
    push!(obs,v ~ expr)
end

function _geometry_expressions(m,geom,amounts,tcx,bindings,eqs)
    t = ModelingToolkit.t
    volumes, pressures = Dict{Symbol,Num}(), Dict{Symbol,Num}()
    for (id,plan) in geom.plans
        if plan.pressure isa FixedPressure
            p = _at_time(plan.pressure.value,_si_value(t,:SI_time,u"s"))
            pressures[id] = p*rate_param(:SI_pressure,1.,ChemUnits.press)
        end
        plan.volume isa Union{_GasEOS,_RemainingVolume} && continue
        volumes[id] = _volume_expression(plan,t,amounts[id],_definition(m,plan.phase),bindings)
    end
    gas = geom.gas
    if !isnothing(gas)
        source = geom.plans[gas].volume
        nRT = sum(values(amounts[gas]))*tcx.R*tcx.T
        if source isa _RemainingVolume
            total = rate_param(:V_total,source.total,ChemUnits.vol)
            volumes[gas] = isempty(volumes) ? total : total - sum(values(volumes))
        elseif source isa _GasEOS
            volumes[gas] = nRT/pressures[gas]
        end
        source isa _GasEOS || (pressures[gas] = nRT/volumes[gas])
    end
    for (id,plan) in geom.plans
        plan.pressure isa SharedPressure && (pressures[id] = pressures[gas])
        plan.volume isa Float64 || _observe!(eqs,_volume_name(plan),volumes[id],ChemUnits.vol)
        haskey(pressures,id) && _observe!(eqs,_pressure_name(plan,geom),pressures[id],ChemUnits.press)
    end
    return volumes,pressures
end

function _lower_bulks(m, instances, geom, checks, consistency)
    t, D = ModelingToolkit.t, ModelingToolkit.D
    T = rate_param(:T, 298.15, ChemUnits.temp)
    tcx = make_thermo_ctx(T, m)
    eqs, obs, bindings = Equation[], Equation[], Pair[]
    amounts = Dict{Symbol,Dict{SpeciesID,Num}}()
    forward = Dict{Tuple{Symbol,Int},Symbol}()
    reserved = Set(Symbol(sp.name) for i in instances for sp in species(m; phase=i.phase))
    for inst in instances
        plan = geom.plans[inst.id]
        nvar = amounts[inst.id] = Dict{SpeciesID,Num}()
        for (k,sp) in enumerate(species(m; phase=inst.phase))
            sp.id == plan.reservoir && continue
            name = Symbol("n_", plan.prefix, k)
            while name in reserved
                name = Symbol("raw_", name)
            end
            nvar[sp.id] = _attach_unit(only(@species ($(name))(t)), ChemUnits.mol)
        end
    end
    volumes, pressures = _geometry_expressions(m,geom,amounts,tcx,bindings,eqs)
    offset = 0
    for inst in instances
        id = inst.id
        plan = geom.plans[id]
        def = _definition(m,inst.phase)
        V, P = volumes[id], get(pressures,id,nothing)
        nvar = amounts[id]
        cvar = Dict(sid => n/V for (sid,n) in nvar)
        if !isnothing(plan.reservoir)
            name = Symbol(plan.prefix,:reservoir)
            fixed = _attach_unit(only(@parameters ($(name))),ChemUnits.conc)
            push!(bindings,fixed=>plan.concentration)
            cvar[plan.reservoir] = fixed
        end
        meff = Any[]
        progress = _volume_progress(m,def.reactions,cvar,V,P,tcx,MechanismConfig(),meff; offset,def)
        for sp in def.species
            rhs = _species_rhs(sp.id, def, progress)
            if sp.id == plan.reservoir
                supply = _attach_unit(only(@variables ($(_supply_name(plan)))(t)),ChemUnits.mol)
                push!(eqs, D(supply) ~ -rhs)
                _observe!(obs,_exchange_name(plan),-rhs,u"mol/s")
            else
                push!(eqs, D(nvar[sp.id]) ~ rhs)
            end
        end
        append!(eqs, meff)
        used = Set([_volume_name(plan),_pressure_name(plan,geom),_supply_name(plan),
                    _exchange_name(plan),Symbol(plan.prefix,:reservoir)])
        append!(obs, _bulk_observations(def,nvar,cvar,used,plan.prefix; complete=_complete(plan)))
        for (j, rx) in enumerate(def.reactions)
            rx.kinetics isa ElementaryArrhenius && (forward[id,j] = Symbol("k_", offset+j, "_A"))
        end
        offset += length(def.reactions)
    end
    sys = _compile_amounts(eqs, obs, bindings, checks, !isnothing(geom.gas), tcx)
    vars = ModelingToolkit.unknowns(sys)
    rows = Dict(v => i for (i,v) in pairs(vars))
    slots = _SpeciesSlot[]
    for inst in instances
        def = _definition(m, inst.phase)
        kind = def === m ? :gas : :bulk
        for sp in def.species
            sp.id == geom.plans[inst.id].reservoir && continue
            i = rows[ModelingToolkit.unwrap(amounts[inst.id][sp.id])]
            push!(slots, _SpeciesSlot(kind, inst.phase, inst.id, sp.name, i, vars[i], :mol,
                                      sp.name, sp.molecular_weight, 0, NaN, NaN))
        end
    end
    sort!(slots; by=s -> s.index)
    gas = Dict(s.species => s for s in slots if s.kind === :gas)
    fixed = Dict(id=>(p.volume isa Float64 ? p.volume : nothing) for (id,p) in geom.plans)
    gas_volume = get(fixed,geom.gas,nothing)
    layout = _StateLayout(gas_volume,geom.ref,geom.normalized,gas_volume,slots,
                          gas,_SpeciesSlot[],fixed)
    sys = ModelingToolkit.setmetadata(sys,_BulkGeometry,geom)
    sys = ModelingToolkit.setmetadata(sys,_StateLayout,layout)
    return _BulkSystem(sys,m,instances,consistency,forward)
end
