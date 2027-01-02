struct _BulkSystem{S}
    sys::S
    mech::Mechanism
    instances::Vector{_BulkInstance}
    forward_params::Dict{Tuple{Symbol,Int},Symbol}
end

const _BulkBatch = BatchReactor{<:_BulkSystem}
extract_system(model::_BulkSystem) = model.sys
Base.show(io::IO, r::_BulkBatch) =
    print(io, "BatchReactor(:$(r.name), isothermal, instances=$(length(r.phase.instances)))")

function _fixed_volumes(instances, volume, reference_volume)
    ref = Interfaces._positive(something(reference_volume, 1.0), ChemUnits.vol, "reference_volume")
    single = length(instances) == 1
    !single && !isnothing(volume) &&
        throw(ArgumentError("specify volume separately for each instance"))
    volumes = Dict{Symbol,Float64}()
    normalized = false
    for (; id, state) in instances
        count(!isnothing, (volume, get(state,:volume,nothing), get(state,:volume_ratio,nothing))) <= 1 ||
            throw(ArgumentError("$id has conflicting volume sources"))
        if haskey(state, :volume_ratio)
            ratio = Interfaces._positive(state.volume_ratio, u"1", "$id volume_ratio")
            size = ratio * ref
            normalized |= isnothing(reference_volume)
        elseif haskey(state, :volume) || !isnothing(volume)
            size = get(state, :volume, volume)
        elseif single
            size = ref
            normalized = isnothing(reference_volume)
        else
            throw(ArgumentError("$id requires volume or volume_ratio in a multi-instance batch"))
        end
        volumes[id] = Interfaces._positive(size, ChemUnits.vol, "$id volume")
    end
    return (; volumes, ref, normalized)
end

function _check_bulk_network(def)
    for sp in def.species
        sp.role === :dynamic || throw(ArgumentError("$(def.id) $(sp.name) requires a dynamic species"))
    end
    for (j, rx) in enumerate(def.reactions)
        label = "$(def.id) reaction $j"
        rev = rx.reverse_policy
        rev isa Union{Irreversible,ExplicitReverse} ||
            throw(ArgumentError("$label requires an explicit reverse rate for reversible bulk chemistry"))
        for kin in (rev isa ExplicitReverse ? (rx.kinetics, rev.rate) : (rx.kinetics,))
            kin isa ElementaryArrhenius ||
                throw(ArgumentError("$label requires ElementaryArrhenius kinetics"))
            all(isfinite, (kin.A, kin.b, kin.Ea)) && kin.A >= 0 ||
                throw(ArgumentError("$label has invalid Arrhenius parameters"))
        end
        isempty(rx.meta.orders) || throw(ArgumentError("$label requires mass-action orders"))
        for side in (rx.reactants, rx.products), x in values(side)
            isfinite(x) && x > 0 || throw(ArgumentError("$label has invalid stoichiometry $x"))
        end
    end
end

function _install_bulks(m, gas, bulks; name, checks, volume, reference_volume, eos)
    if ismissing(gas)
        gas = isnothing(m.gas_id) ? nothing : (phase=m.gas_id,)
    end
    if isnothing(bulks)
        bulks = [(phase=p.id,) for p in m.bulks]
    end
    instances = bulk_instances(m; gas, bulks)
    isnothing(gas) && eos === :ideal_gas &&
        throw(ArgumentError("eos=:ideal_gas requires a gas instance"))
    geom = _fixed_volumes(instances, volume, reference_volume)
    for inst in instances
        def = _definition(m, inst.phase)
        isempty(def.species) && throw(ArgumentError("$(inst.id) has no species"))
        def === m || _check_bulk_network(def)
        _check_bulk_fields(inst, def)
    end
    model = _lower_bulks(m, instances, geom, checks)
    return BatchReactor(model, name)
end

function _lower_bulks(m, instances, geom, checks)
    t, D = ModelingToolkit.t, ModelingToolkit.D
    T = rate_param(:T, 298.15, ChemUnits.temp)
    tcx = make_thermo_ctx(T, m)
    eqs, obs, bindings = Equation[], Equation[], Pair[]
    variables = Dict{Tuple{Symbol,SpeciesID},Num}()
    forward = Dict{Tuple{Symbol,Int},Symbol}()
    reserved = Set(Symbol(sp.name) for i in instances for sp in species(m; phase=i.phase))
    offset = 0
    gas_volume = nothing
    for (i, inst) in enumerate(instances)
        def = _definition(m, inst.phase)
        isgas = def === m
        prefix = "bulk_$(i)_"
        V = _attach_unit(only(@parameters ($(Symbol(prefix, :V)))), ChemUnits.vol)
        push!(bindings, V => geom.volumes[inst.id])
        nvar = Dict{SpeciesID,Num}()
        for (k, sp) in enumerate(def.species)
            name = Symbol("n_", prefix, k)
            while name in reserved
                name = Symbol("raw_", name)
            end
            n = _attach_unit(only(@species ($(name))(t)), ChemUnits.mol)
            variables[inst.id, sp.id] = nvar[sp.id] = n
        end
        cvar = Dict(id => n/V for (id,n) in nvar)
        P = nothing
        if isgas
            gas_volume = geom.volumes[inst.id]
            P = _attach_unit(only(@variables P(t)), ChemUnits.press)
            push!(_needs_P(m) ? eqs : obs, P ~ sum(values(nvar))*tcx.R*T/V)
        end
        meff = Any[]
        progress = _volume_progress(m, def.reactions, cvar, V, P, tcx, MechanismConfig(), meff; offset)
        for sp in def.species
            push!(eqs, D(nvar[sp.id]) ~ _species_rhs(sp.id, def, progress))
        end
        append!(eqs, meff)
        append!(obs, _bulk_observations(def, nvar, cvar, Set([getname(V)]), prefix))
        for (j, rx) in enumerate(def.reactions)
            rx.kinetics isa ElementaryArrhenius && (forward[inst.id, j] = Symbol("k_", offset+j, "_A"))
        end
        offset += length(def.reactions)
    end
    sys = _compile_amounts(eqs, obs, bindings, checks, !isnothing(gas_volume), tcx)
    vars = ModelingToolkit.unknowns(sys)
    rows = Dict(v => i for (i,v) in pairs(vars))
    slots = _SpeciesSlot[]
    for inst in instances
        def = _definition(m, inst.phase)
        kind = def === m ? :gas : :bulk
        for sp in def.species
            i = rows[ModelingToolkit.unwrap(variables[inst.id, sp.id])]
            push!(slots, _SpeciesSlot(kind, inst.phase, inst.id, sp.name, i, vars[i], :mol,
                                      sp.name, sp.molecular_weight, 0, NaN, NaN))
        end
    end
    sort!(slots; by=s -> s.index)
    gas = Dict(s.species => s for s in slots if s.kind === :gas)
    layout = _StateLayout(gas_volume, geom.ref, geom.normalized, gas_volume, slots,
                          gas, _SpeciesSlot[], geom.volumes)
    return _BulkSystem(ModelingToolkit.setmetadata(sys, _StateLayout, layout), m, instances, forward)
end
