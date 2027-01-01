const _CoupledBatch = BatchReactor{<:Interfaces.InterfaceSystem}

function _gas_only(m)
    catalog = PhaseCatalog(gas_id=m.gas_id,gas_state=m.gas_state,gas_source=m.gas_source,
                           gas_rows=m.gas_rows)
    Mechanism(m.species,m.reactions,m.thermo,m.elements,m.gas_constant,m.reference_pressure,catalog)
end

function _install(m, specs; name, mode, energy, constraint, eos, state_basis,
                  thermo_data, reverse_rate, checks, site_balance, volume, reference_volume)
    mode in (nothing,:kinetic) && eos === :off && state_basis === :concentration &&
        constraint in (:none,:constant_volume) && thermo_data in (:none,:nasa7,:nasa9) &&
        reverse_rate in (:irreversible,:thermo_equilibrium) ||
        throw(ArgumentError("surfaces require kinetic input, fixed volume and eos=:off"))
    _check_references(keys(m.phase_models),m.connections)
    _check_physics(m.phase_models,m.connections)
    air = Interfaces.GasPhase(Symbol(m.gas_id),m)
    bound = Dict{String,Interfaces.Interface}()
    instances = Interfaces.InterfaceInstance[]
    for spec in specs
        haskey(spec,:phase) || throw(ArgumentError("missing surface phase"))
        phase = String(spec.phase)
        def = _surface(m,phase)
        any(link -> link.phase == phase && link.adjacent == [m.gas_id],m.connections) ||
            throw(ArgumentError("$phase must declare adjacency to $(m.gas_id)"))
        if site_balance === :eliminate && isnothing(def.vacancy)
            throw(ArgumentError("$phase has no identified vacancy, provide vacancies in load_mechanism"))
        end
        id = Symbol(get(spec,:id,phase))
        !isempty(String(id)) || throw(ArgumentError("empty instance id for $phase"))
        any(i -> i.id == id, instances) && throw(ArgumentError("duplicate instance id $id"))
        all(k -> k in (:phase,:id,:area_per_volume,:radius,:number_density),keys(spec)) ||
            throw(ArgumentError("$id expects phase, id and area_per_volume or radius and number_density"))
        interface = get!(bound,phase) do
            Interfaces._bind_surface(air,def)
        end
        push!(instances,Interfaces.InterfaceInstance(id,interface;
            area_per_volume=get(spec,:area_per_volume,nothing),radius=get(spec,:radius,nothing),
            number_density=get(spec,:number_density,nothing)))
    end
    BatchReactor(Interfaces.couple(air,instances;energy,site_balance,checks,volume,reference_volume),name)
end

Base.show(io::IO,r::_CoupledBatch) =
    print(io,"BatchReactor(:$(r.name), energy=$(r.phase.energy), instances=$(length(r.phase.instances)))")

surface_rates(r::_CoupledBatch,id,u;kwargs...) = surface_rates(r.phase,Symbol(id),u;kwargs...)
surface_coverages(r::_CoupledBatch,id,u) = surface_coverages(r.phase,Symbol(id),u)
diagnostics(r::_CoupledBatch,u,t;kwargs...) = diagnostics(r.phase,u,t;kwargs...)

function _composition(raw,label,unit=u"1")
    values = Dict{String,Float64}()
    entries = raw isa AbstractString ? (split(kv, ':'; limit=2) for kv in split(raw,',')) : pairs(raw)
    for (k,v) in entries
        name = strip(String(k))
        haskey(values,name) && throw(ArgumentError("duplicate $label $name"))
        x = v isa AbstractString ? parse(Float64,strip(v)) : canonical(v, unit)
        isfinite(x) && x >= 0 || throw(ArgumentError("$label $name must be finite and nonnegative"))
        values[name] = x
    end
    return values
end

function _concentrations(m,T,P,X,Y,concentrations)
    state = m.gas_state
    if !isnothing(concentrations)
        any(!isnothing,(X,Y,P)) && throw(ArgumentError("concentrations conflict with X, Y or pressure"))
        c = _composition(concentrations,"concentrations",ChemUnits.conc)
        keys(c) == Set(s.name for s in m.species) ||
            throw(ArgumentError("concentrations requires every gas species"))
        return c
    end
    if isnothing(X) && isnothing(Y)
        X,Y = get(state,"X",nothing),get(state,"Y",nothing)
    end
    isnothing(X) || isnothing(Y) || throw(ArgumentError("specify X or Y, not both"))
    P = something(P,get(state,"P",nothing))
    P > 0 && isfinite(P) || throw(ArgumentError("initial pressure must be positive and finite"))
    x = _composition(something(X,Y), isnothing(X) ? "Y" : "X")
    unknown = setdiff(keys(x),[s.name for s in m.species])
    isempty(unknown) || throw(ArgumentError("unknown gas species $unknown"))
    if isnothing(X)
        for s in m.species
            haskey(x,s.name) || continue
            isfinite(s.molecular_weight) && s.molecular_weight > 0 || throw(ArgumentError("Y requires molecular weight for $(s.name)"))
            x[s.name] /= s.molecular_weight
        end
    end
    total = sum(values(x))
    isfinite(total) && total > 0 || throw(ArgumentError("composition must have a positive finite sum"))
    return Dict(s.name=>get(x,s.name,0.)/total*P/(m.gas_constant*T) for s in m.species)
end

struct _BatchState <: AbstractDict{String,Float64}
    concentrations::Dict{String,Float64}
    temperature::Float64
    pressure::Union{Nothing,Float64}
end

Base.getindex(s::_BatchState,k) = s.concentrations[k]
Base.get(s::_BatchState,k,default) = get(s.concentrations,k,default)
Base.get(f::Function,s::_BatchState,k) = get(f,s.concentrations,k)
Base.iterate(s::_BatchState,args...) = iterate(s.concentrations,args...)
Base.length(s::_BatchState) = length(s.concentrations)
Base.copy(s::_BatchState) = _BatchState(copy(s.concentrations),s.temperature,s.pressure)
Base.setindex!(s::_BatchState,x,k) = (s.concentrations[k] = x; s)

function _prepare(r; temperature=nothing, pressure=nothing, X=nothing, Y=nothing,
                  concentrations=nothing, amounts=nothing, mole_fractions=nothing,
                  mass_fractions=nothing, coverages=Dict(), u0=nothing)
    count(!isnothing,(X,Y,concentrations,amounts,mole_fractions,mass_fractions)) <= 1 ||
        throw(ArgumentError("conflicting gas composition bases"))
    isnothing(mole_fractions) || (X = mole_fractions)
    isnothing(mass_fractions) || (Y = mass_fractions)
    layout = state_layout(r)
    constP = isnothing(layout.volume)
    saved_pressure = nothing
    coupled = r isa _CoupledBatch
    m = coupled ? r.phase.air.mech : r.phase.mech
    instances = coupled ? r.phase.instances : ()
    state = m.gas_state
    Tg = get(state,"T",nothing)
    if u0 isa _BatchState
        isnothing(temperature) && (temperature = u0.temperature)
        saved_pressure = u0.pressure
        u0 = u0.concentrations
    end
    T = isnothing(temperature) ? Tg : canonical(temperature, ChemUnits.temp)
    isnothing(pressure) || (pressure = canonical(pressure, ChemUnits.press))
    missing = String[]
    isnothing(T) && push!(missing,"temperature")
    if !isnothing(u0)
        all(isnothing,(X,Y,pressure,concentrations,amounts)) && isempty(coverages) ||
            throw(ArgumentError("u0 conflicts with composition, concentrations, pressure or coverages"))
    elseif isnothing(concentrations) && isnothing(amounts)
        isnothing(pressure) && !haskey(state,"P") && push!(missing,"pressure")
        all(isnothing,(X,Y)) && !haskey(state,"X") && !haskey(state,"Y") && push!(missing,"X or Y")
    end
    local_θ = Dict{Symbol,Dict{String,Float64}}()
    supplied = Dict(Symbol(k)=>v for (k,v) in pairs(coverages))
    length(supplied) == length(coverages) || throw(ArgumentError("duplicate coverages instance"))
    for inst in instances
        def = m.surfaces[String(inst.interface.surface.id)]
        Ts = get(def.state,"T",nothing)
        if !isnothing(Tg) && !isnothing(Ts) && Tg != Ts
            @warn "Gas $(m.gas_id) declares $Tg K, surface $(def.id) declares $Ts K. Using $T K for all phases."
        end
        isnothing(u0) || continue
        raw = pop!(supplied,inst.id,get(def.state,"coverages",nothing))
        if isnothing(raw) || isempty(raw)
            push!(missing,"coverages[$(inst.id)]")
        else
            local_θ[inst.id] = _composition(raw,"$(inst.id) coverages")
        end
    end
    isempty(supplied) || throw(ArgumentError("unknown coverages instances $(keys(supplied))"))
    isempty(missing) || throw(ArgumentError("missing initial $(join(missing,", "))"))
    T > 0 && isfinite(T) || throw(ArgumentError("temperature must be finite and positive"))
    !isnothing(u0) && return u0,T,saved_pressure
    P = constP ? something(pressure, get(state,"P",nothing), P_STD) : nothing
    if !isnothing(amounts)
        !constP && !isnothing(pressure) && throw(ArgumentError("amounts conflict with pressure at fixed volume"))
        gas = _composition(amounts, "amounts", ChemUnits.mol)
        issubset(keys(gas), keys(layout.gas)) || throw(ArgumentError("unknown species in amounts"))
        gas = Dict(s.name=>get(gas,s.name,0.) for s in m.species)
        constP || (gas = Dict(k=>v/layout.volume for (k,v) in gas))
    else
        constP && isnothing(layout.initial_volume) &&
            throw(ArgumentError("constant-pressure concentrations or fractions require an initial volume"))
        gas = _concentrations(m,T,pressure,X,Y,concentrations)
        if constP
            if !isnothing(concentrations)
                P = sum(values(gas))*m.gas_constant*T
            end
            gas = Dict(k=>v*layout.initial_volume for (k,v) in gas)
        end
    end
    if constP
        isfinite(P) && P > 0 && sum(values(gas)) > 0 ||
            throw(ArgumentError("constant pressure requires positive pressure and total moles"))
        gas = Dict("n_" * k => v for (k,v) in gas)
    end
    all(isfinite, values(gas)) || throw(ArgumentError("nonfinite initial composition"))
    return (coupled ? initial_state(r.phase,gas;coverages=local_θ) : gas), T, P
end

"""
    initial_state(reactor; temperature, pressure, X, Y, concentrations, amounts, coverages)

Specify one gas composition using amounts (mol), concentrations (mol/m³),
X or mole_fractions, Y or mass_fractions. At fixed volume the dictionary uses
gas concentrations and reference inventories (mol/m³). At constant pressure
gas keys `n_A` denote mol. Pass the result as `u0` to reuse the resolved
temperature and constant pressure.
"""
function initial_state(r::BatchReactor;u0=nothing,kwargs...)
    isnothing(u0) || throw(ArgumentError("use concentrations and coverages to construct an initial state"))
    return _BatchState(_prepare(r;kwargs...)...)
end

function _gas_inputs(r;params,kwargs...)
    gas,T,P = _prepare(r;kwargs...)
    sys = extract_system(r)
    for (key,_) in params
        name = key isa Symbol ? key : ModelingToolkit.getname(key)
        !isnothing(P) && name === :P && throw(ArgumentError("duplicate pressure"))
        name === :T && throw(ArgumentError("specify temperature only through temperature"))
    end
    if r.phase.config.energy === :adiabatic
        haskey(gas,"T") && throw(ArgumentError("duplicate temperature in u0"))
        gas = merge(gas,Dict("T"=>T))
    else
        for param in ModelingToolkit.parameters(sys)
            if ModelingToolkit.getname(param) === :T
                params = Pair[params...,param=>T]
                break
            end
        end
    end
    isnothing(P) || (params = Pair[params..., sys.P=>P])
    return gas,params
end

function build_problem(r::BatchReactor, tspan; temperature=nothing, pressure=nothing, X=nothing,
                       Y=nothing, concentrations=nothing, amounts=nothing, mole_fractions=nothing,
                       mass_fractions=nothing, coverages=Dict(),u0=nothing,params=Pair[],kwargs...)
    inputs = (; temperature,pressure,X,Y,concentrations,amounts,mole_fractions,mass_fractions,coverages,u0)
    if r isa _CoupledBatch
        init,T,_ = _prepare(r; inputs...)
        return build_problem(r.phase,init,tspan;temperature=T,params,kwargs...)
    end
    init,ps = _gas_inputs(r;params,inputs...)
    build_problem(r.phase,init,tspan;params=ps,kwargs...)
end

build_problem(r::BatchReactor{ChemPhaseSystem},u0::_BatchState,tspan;kwargs...) =
    build_problem(r,tspan;u0,kwargs...)

build_problem(r::_CoupledBatch,u0::AbstractDict,tspan;kwargs...) = build_problem(r,tspan;u0,kwargs...)

function simulate(r::_CoupledBatch,tspan=(0.,1.);temperature=nothing, pressure=nothing,
                  X=nothing,Y=nothing,concentrations=nothing,amounts=nothing,
                  mole_fractions=nothing,mass_fractions=nothing,coverages=Dict(),u0=nothing,
                  solver=Rodas5P(),reltol=1e-8,abstol=1e-18,kwargs...)
    init,T,_ = _prepare(r;temperature,pressure,X,Y,concentrations,amounts,mole_fractions,mass_fractions,coverages,u0)
    simulate(r.phase,tspan;u0=init,temperature=T,solver,reltol,abstol,kwargs...)
end
