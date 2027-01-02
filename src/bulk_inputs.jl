const _COMPOSITION_KEYS = (:amounts, :concentrations, :inventories, :mole_fractions, :mass_fractions)
const _BULK_INPUTS = (_COMPOSITION_KEYS..., :pressure, :total_amount, :total_concentration)

struct _BulkState
    amounts::Dict{Tuple{Symbol,String},Float64}
    temperature::Float64
    phases::Dict{Symbol,Symbol}
end

Base.getindex(s::_BulkState, instance, name) = s.amounts[Symbol(instance), String(name)]

function _check_fields(id, state, allowed)
    state isa NamedTuple || throw(ArgumentError("$id requires a named tuple of initial values"))
    for key in keys(state)
        key in allowed || throw(ArgumentError("$id unknown field $key"))
    end
    count(k -> haskey(state, k), _COMPOSITION_KEYS) <= 1 ||
        throw(ArgumentError("$id has conflicting composition bases"))
end

function _check_bulk_fields(inst, def)
    allowed = (_BULK_INPUTS..., :temperature)
    def isa Mechanism || _check_fields(inst.id, def.state, allowed)
    _check_fields(inst.id, inst.state, (allowed..., :volume, :volume_ratio))
end

function _declared_state(m::Mechanism)
    aliases = (("T", :temperature), ("P", :pressure), ("X", :mole_fractions), ("Y", :mass_fractions))
    return (; (key => m.gas_state[src] for (src,key) in aliases if haskey(m.gas_state,src))...)
end
_declared_state(def::_BulkDefinition) = def.state

function _bulk_temperature(model, temperature)
    isnothing(temperature) || return Interfaces._positive(temperature, ChemUnits.temp, "temperature")
    T = nothing
    for inst in model.instances
        state = _declared_state(_definition(model.mech, inst.phase))
        raw = get(inst.state, :temperature, get(state, :temperature, nothing))
        isnothing(raw) && continue
        x = Interfaces._positive(raw, ChemUnits.temp, "$(inst.id) temperature")
        isnothing(T) || T == x ||
            throw(ArgumentError("$(inst.id) temperature $x conflicts with $T, specify a shared temperature"))
        T = x
    end
    isnothing(T) && throw(ArgumentError("missing shared temperature"))
    return T
end

function _bulk_values(id, basis, raw, unit, species)
    label = "$id $basis"
    raw isa Union{NamedTuple,AbstractDict,AbstractString} ||
        throw(ArgumentError("$label requires a species table"))
    table = try
        _composition(raw, label, unit)
    catch err
        err isa Union{ArgumentError,ErrorException,MethodError,BoundsError,InexactError} || rethrow()
        throw(ArgumentError("$label has invalid values $raw: $(sprint(showerror,err))"))
    end
    unknown = setdiff(keys(table), [s.name for s in species])
    isempty(unknown) || throw(ArgumentError("$label has unknown species $unknown"))
    return [get(table, sp.name, 0.0) for sp in species]
end

function _fraction_amounts!(x, basis, species, id, opts, V, gas_scale)
    if basis === :mass_fractions
        for (i, sp) in enumerate(species)
            iszero(x[i]) && continue
            mw = Interfaces._positive(sp.molecular_weight, ChemUnits.molmass, "$id $(sp.name) molecular weight")
            x[i] /= mw
        end
    end
    total = sum(x)
    isfinite(total) && total > 0 || throw(ArgumentError("$id $basis requires a positive finite sum"))
    haskey(opts,:total_amount) && haskey(opts,:total_concentration) &&
        throw(ArgumentError("$id conflicting fraction scales"))
    scale = if haskey(opts, :total_amount)
        Interfaces._positive(opts.total_amount, ChemUnits.mol, "$id total_amount")
    elseif haskey(opts, :total_concentration)
        Interfaces._positive(opts.total_concentration, ChemUnits.conc, "$id total_concentration") * V
    elseif !isnothing(gas_scale)
        gas_scale
    else
        throw(ArgumentError("$id $basis requires total_amount, total_concentration or gas pressure"))
    end
    isfinite(scale) && scale > 0 || throw(ArgumentError("$id invalid fraction scale $scale"))
    x .= (x ./ total) .* scale
end

function _gas_pressure(id, n, R, T, V)
    actual = n * R * T / V
    isfinite(actual) && actual > 0 || throw(ArgumentError("$id requires positive finite gas pressure"))
    return actual
end

function _bulk_composition(m, inst, V, ref, T, override)
    id = inst.id
    def = _definition(m, inst.phase)
    declared = _declared_state(def)
    layers = (override, inst.state, declared)
    selected = findfirst(layer -> any(k -> haskey(layer,k), _COMPOSITION_KEYS), layers)
    isnothing(selected) && throw(ArgumentError("$id missing initial composition"))
    layer = layers[selected]
    basis = only(k for k in _COMPOSITION_KEYS if haskey(layer,k))
    fractions = basis in (:mole_fractions, :mass_fractions)
    unit = fractions ? u"1" : basis === :amounts ? ChemUnits.mol : ChemUnits.conc
    x = _bulk_values(id, basis, layer[basis], unit, def.species)
    opts = merge(declared, inst.state, override)
    P = if haskey(opts, :pressure) && (fractions || haskey(override,:pressure) ||
                                     haskey(inst.state,:pressure) || selected == length(layers))
        Interfaces._positive(opts.pressure, ChemUnits.press, "$id pressure")
    end
    if fractions
        gas_scale = def === m && !isnothing(P) ? P * V / (m.gas_constant * T) : nothing
        _fraction_amounts!(x, basis, def.species, id, opts, V, gas_scale)
    else
        for source in layers[1:selected]
            (haskey(source,:total_amount) || haskey(source,:total_concentration)) &&
                throw(ArgumentError("$id $basis conflicts with a fraction scale"))
        end
        x .*= basis === :concentrations ? V : basis === :inventories ? ref : 1.0
    end
    all(isfinite, x) || throw(ArgumentError("$id nonfinite amounts after conversion from $basis"))
    if def === m
        actual = _gas_pressure(id, sum(x), m.gas_constant, T, V)
        isnothing(P) || isapprox(actual, P; rtol=1e-10) ||
            throw(ArgumentError("$id initial pressure $P conflicts with the gas composition ($actual Pa)"))
    end
    return x
end

function initial_state(r::_BulkBatch; temperature=nothing, initials=(;), kwargs...)
    model = r.phase
    layout = state_layout(r)
    T = _bulk_temperature(model, temperature)
    initials isa Union{NamedTuple,AbstractDict} || throw(ArgumentError("initials requires an instance table"))
    overrides = Dict{Symbol,Any}(_phase_id(k, "initials instance")=>v for (k,v) in pairs(initials))
    length(overrides) == length(initials) || throw(ArgumentError("duplicate instance in initials"))
    if !isempty(kwargs)
        isempty(overrides) && length(model.instances) == 1 ||
            throw(ArgumentError("use initials keyed by instance for multiple compositions"))
        overrides[only(model.instances).id] = (; kwargs...)
    end
    amounts = Dict{Tuple{Symbol,String},Float64}()
    for inst in model.instances
        override = pop!(overrides, inst.id, (;))
        _check_fields(inst.id, override, _BULK_INPUTS)
        V = layout.bulk_volumes[inst.id]
        x = _bulk_composition(model.mech, inst, V, layout.reference_volume, T, override)
        for (sp,n) in zip(species(model.mech; phase=inst.phase), x)
            amounts[inst.id, sp.name] = n
        end
    end
    isempty(overrides) || throw(ArgumentError("unknown initial instances $(keys(overrides))"))
    return _BulkState(amounts, T, Dict(i.id=>i.phase for i in model.instances))
end
