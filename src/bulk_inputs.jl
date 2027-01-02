const _COMPOSITION_KEYS = (:amounts, :concentrations, :inventories, :mole_fractions, :mass_fractions)
const _BULK_INPUTS = (_COMPOSITION_KEYS..., :pressure, :total_amount, :total_concentration)

struct _BulkState
    amounts::Dict{Tuple{Symbol,String},Float64}
    temperature::Float64
    phases::Dict{Symbol,Symbol}
    volumes::Dict{Symbol,Float64}
    pressures::Dict{Symbol,Float64}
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
    if !(def isa Mechanism)
        _check_fields(inst.id, def.state, allowed)
        _check_initial_pressure(inst.id,def.state)
    end
    _check_fields(inst.id, inst.state, (allowed..., :volume, :volume_ratio, :solvent, :volume_min, :initial_volume))
end

function _check_initial_pressure(id, state)
    get(state,:pressure,nothing) isa Union{FixedPressure,SharedPressure} &&
        throw(ArgumentError("$id install a pressure model on the instance, initial pressure must be a scalar"))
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
    return table
end

function _fractions!(x,basis,species,id)
    if basis === :mass_fractions
        for (i, sp) in enumerate(species)
            iszero(x[i]) && continue
            mw = Interfaces._positive(sp.molecular_weight, ChemUnits.molmass, "$id $(sp.name) molecular weight")
            x[i] /= mw
        end
    end
    total = sum(x)
    isfinite(total) && total > 0 || throw(ArgumentError("$id $basis requires a positive finite sum"))
    x ./= total
end

function _gas_pressure(id, n, R, T, V)
    actual = n * R * T / V
    isfinite(actual) && actual > 0 || throw(ArgumentError("$id requires positive finite gas pressure"))
    return actual
end

function _check_value(id,label,given,actual)
    isnothing(given) || isapprox(given,actual;rtol=1e-10) ||
        throw(ArgumentError("$id $label $given conflicts with calculated $actual"))
    return actual
end

function _initial_volume(plan, t, n, P, RT, occupied)
    source = plan.volume
    if source isa PartialMolarVolume
        _valid_background(plan,_at_time(source.background,t)) ||
            throw(ArgumentError("$(plan.instance) invalid background volume"))
    end
    V = if source isa _RemainingVolume
        source.total - occupied
    elseif source isa _GasEOS
        sum(n)*RT/P
    else
        _local_volume(source,t,n)
    end
    V = Interfaces._positive(V,ChemUnits.vol,"$(plan.instance) volume")
    isnothing(plan.minimum) || V > plan.minimum ||
        throw(ArgumentError("$(plan.instance) initial volume $V must exceed volume_min $(plan.minimum)"))
    return _check_value(plan.instance,"initial_volume",plan.initial_volume,V)
end

function _bulk_composition(m,inst,plan,ref,T,t,override,occupied)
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
    table = _bulk_values(id,basis,layer[basis],unit,def.species)
    solvent = plan.solvent
    if solvent isa Dynamic
        haskey(table,String(solvent.species)) ||
            throw(ArgumentError("$id missing dynamic solvent $(solvent.species) in $basis"))
    elseif solvent isa Reservoir
        !haskey(table,String(solvent.species)) ||
            throw(ArgumentError("$id reservoir $(solvent.species) cannot have an initial amount"))
    end
    fractions && !_complete(plan) &&
        throw(ArgumentError("$id fractions require complete composition"))
    members = [sp for sp in def.species if sp.id != plan.reservoir]
    x = [get(table,s.name,0.) for s in members]
    names = Tuple(Symbol(s.name) for s in members)
    opts = merge(declared, inst.state, override)
    P = if haskey(opts,:pressure) && !(opts.pressure isa Union{FixedPressure,SharedPressure}) &&
           (fractions || haskey(override,:pressure) || haskey(inst.state,:pressure) || selected == 3)
        Interfaces._positive(opts.pressure,ChemUnits.press,"$id pressure")
    end
    if plan.pressure isa FixedPressure
        actual = Interfaces._positive(_at_time(plan.pressure.value,t),ChemUnits.press,"$id pressure")
        P = _check_value(id,"pressure",P,actual)
    end
    source = plan.volume
    V = if source isa Float64 || (source isa Function && applicable(source,t))
        Interfaces._positive(_local_volume(source,t,nothing),ChemUnits.vol,"$id volume")
    elseif source isa _RemainingVolume
        Interfaces._positive(source.total-occupied,ChemUnits.vol,"$id remaining gas volume")
    else
        plan.initial_volume
    end
    if source isa PartialMolarVolume
        bg = Interfaces._nonnegative(_at_time(source.background,t),ChemUnits.vol,"$id background volume")
        vbar = [source.volumes[name] for name in names]
    end
    local_scale = basis === :concentrations
    if fractions
        _fractions!(x,basis,members,id)
        haskey(opts,:total_amount) && haskey(opts,:total_concentration) &&
            throw(ArgumentError("$id conflicting fraction scales"))
        scale = if haskey(opts,:total_amount)
            Interfaces._positive(opts.total_amount,ChemUnits.mol,"$id total_amount")
        elseif haskey(opts,:total_concentration)
            local_scale = true
            Interfaces._positive(opts.total_concentration,ChemUnits.conc,"$id total_concentration")
        elseif def === m && !isnothing(P) && !isnothing(V)
            P*V/(m.gas_constant*T)
        elseif source isa PartialMolarVolume && !isnothing(V)
            (V-bg)/sum(x .* vbar)
        else
            throw(ArgumentError("$id $basis requires a total amount, concentration or initial volume and model"))
        end
        isfinite(scale) && scale > 0 || throw(ArgumentError("$id invalid fraction scale $scale"))
        x .*= scale
    else
        for inputs in layers[1:selected]
            (haskey(inputs,:total_amount) || haskey(inputs,:total_concentration)) &&
                throw(ArgumentError("$id $basis conflicts with a fraction scale"))
        end
        basis === :inventories && (x .*= ref)
    end
    if local_scale
        if isnothing(V) && source isa PartialMolarVolume && bg > 0
            V = Interfaces._positive(bg/(1-sum(x .* vbar)),ChemUnits.vol,"$id volume closure")
        end
        isnothing(V) && throw(ArgumentError("$id $basis needs initial_volume to resolve the volume constraint"))
        x .*= V
    end
    all(isfinite,x) || throw(ArgumentError("$id nonfinite amounts after conversion from $basis"))
    n = NamedTuple{names}(Tuple(x))
    actual = _initial_volume(plan,t,n,P,m.gas_constant*T,occupied)
    if def === m
        P = _check_value(id,"initial pressure",P,_gas_pressure(id,sum(x),m.gas_constant,T,actual))
    end
    return n,actual,P
end

function initial_state(r::_BulkBatch; temperature=nothing, initials=(;), t=0., kwargs...)
    model = r.phase
    geom = _bulk_geometry(model.sys)
    T = _bulk_temperature(model,temperature)
    initials isa Union{NamedTuple,AbstractDict} || throw(ArgumentError("initials requires an instance table"))
    overrides = Dict{Symbol,Any}(_phase_id(k,"initials instance")=>v for (k,v) in pairs(initials))
    length(overrides) == length(initials) || throw(ArgumentError("duplicate instance in initials"))
    if !isempty(kwargs)
        isempty(overrides) && length(model.instances) == 1 ||
            throw(ArgumentError("use initials keyed by instance for multiple compositions"))
        overrides[only(model.instances).id] = (; kwargs...)
    end
    amounts = Dict{Tuple{Symbol,String},Float64}()
    volumes,pressures = Dict{Symbol,Float64}(),Dict{Symbol,Float64}()
    for inst in Iterators.reverse(model.instances)
        id = inst.id
        override = pop!(overrides,id,(;))
        _check_fields(id,override,_BULK_INPUTS)
        _check_initial_pressure(id,override)
        n,V,P = _bulk_composition(model.mech,inst,geom.plans[id],geom.ref,T,t,override,
                                  id === geom.gas ? sum(values(volumes)) : 0.)
        volumes[id] = V
        isnothing(P) || (pressures[id] = P)
        for (sp,x) in pairs(n)
            amounts[id,String(sp)] = x
        end
    end
    for (id,plan) in geom.plans
        if plan.pressure isa SharedPressure
            pressures[id] = _check_value(id,"shared pressure",get(pressures,id,nothing),pressures[geom.gas])
        end
    end
    isempty(overrides) || throw(ArgumentError("unknown initial instances $(keys(overrides))"))
    return _BulkState(amounts,T,Dict(i.id=>i.phase for i in model.instances),volumes,pressures)
end

function _bulk_parameters(model, temperature, params)
    ps = Dict(getname(p) => p for p in ModelingToolkit.parameters(model.sys))
    inputs = Pair[]
    haskey(ps, :T) && push!(inputs, ps[:T] => temperature)
    seen = Set{Symbol}()
    for (key,value) in params
        name = get(model.forward_params, key, nothing)
        !isnothing(name) && haskey(ps, name) ||
            throw(ArgumentError("expected parameter (instance, elementary reaction index), got $key"))
        name in seen && throw(ArgumentError("duplicate parameter $key"))
        push!(seen, name)
        isfinite(value) && value >= 0 || throw(ArgumentError("invalid forward A for $key"))
        push!(inputs, ps[name] => value)
    end
    return inputs
end

function _instance_consistency(m,def,plan,u0,V,P,mode,overrides)
    id = plan.instance
    concentrations = if any(_has_bulk_rate,def.reactions)
        Dict(s.id => s.id == plan.reservoir ? plan.concentration : u0[id,s.name]/V for s in def.species)
    end
    return _phase_consistency(m,def,id,u0.temperature,mode; overrides,pressure=P,
                              reservoir=plan.reservoir,concentrations)
end

"""
    check_thermodynamic_consistency(reactor; params=[], mode, initial_inputs...)

Check each installed bulk instance at its initial state. Use the same initial
inputs as for `initial_state`. The `instances` table reports excluded reservoir
reactions and the conditions used for each local comparison.
"""
function check_thermodynamic_consistency(r::_BulkBatch; params=Pair[], mode=r.phase.consistency, kwargs...)
    u0 = initial_state(r; kwargs...)
    _bulk_parameters(r.phase,u0.temperature,params)
    overrides = Dict(params)
    m = r.phase.mech
    instances = Dict{Symbol,NamedTuple}()
    for (id,plan) in _bulk_geometry(r.phase.sys).plans
        def = _definition(m,plan.phase)
        instances[id] = _instance_consistency(m,def,plan,u0,u0.volumes[id],
                                              get(u0.pressures,id,nothing),mode,overrides)
    end
    return (; temperature=u0.temperature, mode, instances)
end

function build_problem(r::_BulkBatch, tspan; u0=nothing, temperature=nothing, params=Pair[],
                       abstol=1e-12, abstol_basis=:legacy, reltol=1e-8,
                       negative_tolerance=1e-12, callback=nothing, kwargs...)
    if isnothing(u0)
        u0 = initial_state(r; temperature, t=first(tspan), kwargs...)
    else
        u0 isa _BulkState && isempty(kwargs) && isnothing(temperature) ||
            throw(ArgumentError("pass the result of initial_state as u0 without other initial inputs"))
    end
    sys = extract_system(r)
    layout = state_layout(sys)
    slots = layout.slots
    all(i -> get(u0.phases, i.id, nothing) == i.phase, r.phase.instances) ||
        throw(ArgumentError("u0 phase or instance does not match this reactor"))
    length(u0.amounts) == length(slots) || throw(ArgumentError("incompatible bulk initial state"))
    inputs = _bulk_parameters(r.phase, u0.temperature, params)
    for s in slots
        n = get(u0.amounts, (s.instance,s.species), NaN)
        isfinite(n) && n >= 0 || throw(ArgumentError("invalid initial amount for $(s.instance) $(s.species)"))
        push!(inputs, s.variable => n)
    end
    geom = _bulk_geometry(sys)
    overrides = Dict(params)
    m = r.phase.mech
    initial_volumes = Dict{Symbol,Float64}()
    for inst in Iterators.reverse(r.phase.instances)
        id = inst.id
        plan = geom.plans[id]
        def = _definition(m,inst.phase)
        n = (; (Symbol(s.name)=>u0[id,s.name] for s in def.species if s.id != plan.reservoir)...)
        T = u0.temperature
        P = get(u0.pressures,id,nothing)
        if plan.pressure isa FixedPressure
            expected = Interfaces._positive(_at_time(plan.pressure.value,first(tspan)), ChemUnits.press, "$id pressure")
            P = _check_value(id,"pressure",P,expected)
        elseif plan.pressure isa SharedPressure
            haskey(u0.pressures,geom.gas) || throw(ArgumentError("$id missing shared gas pressure"))
            P = _check_value(id,"shared pressure",P,u0.pressures[geom.gas])
        end
        occupied = id === geom.gas ? sum(values(initial_volumes)) : 0.
        V = _initial_volume(plan,first(tspan),n,P,m.gas_constant*T,occupied)
        initial_volumes[id] = _check_value(id,"initial volume",u0.volumes[id],V)
        if id === geom.gas
            P = _check_value(id,"pressure",P,_gas_pressure(id,sum(n),m.gas_constant,T,V))
        end
        if !isnothing(plan.reservoir)
            push!(inputs,getproperty(sys,_supply_name(plan))=>0.)
        end
        _instance_consistency(m,def,plan,u0,V,P,r.phase.consistency,overrides)
    end
    tol = solver_abstol(sys,negative_tolerance; basis=abstol_basis,initial_volumes)
    options = _tolerance_options(sys,abstol,abstol_basis; initial_volumes)
    domain = _bulk_domain(sys,geom,slots,tol,callback)
    return ODEProblem(sys,inputs,tspan; reltol,domain...,options...)
end

build_problem(r::_BulkBatch, u0, tspan; kwargs...) = build_problem(r, tspan; u0, kwargs...)

function simulate(r::_BulkBatch, tspan=(0.,1.); solver=Rodas5P(), kwargs...)
    problem_keys = (_BULK_INPUTS..., :initials, :u0, :temperature, :params, :abstol, :abstol_basis,
                    :reltol, :negative_tolerance, :callback)
    inputs = (; (k => v for (k,v) in kwargs if k in problem_keys)...)
    prob = build_problem(r, tspan; inputs...)
    return solve(prob, solver; Base.structdiff((; kwargs...), inputs)...)
end
