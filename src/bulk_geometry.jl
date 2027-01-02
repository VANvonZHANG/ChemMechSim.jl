"An untracked solvent. Optionally name the species that must be absent."
struct Implicit
    species::Union{Nothing,Symbol}
end
Implicit() = Implicit(nothing)

"An explicit solvent with one finite mol inventory and a required initial value."
struct Dynamic
    species::Symbol
end

"A solvent at fixed concentration or activity with a signed exchange balance."
struct Reservoir
    species::Symbol
    concentration::Union{Nothing,Float64}
    activity::Union{Nothing,Float64}
    function Reservoir(species; concentration=nothing, activity=nothing)
        isnothing(concentration) != isnothing(activity) ||
            throw(ArgumentError("reservoir $species requires either concentration or activity"))
        c = isnothing(concentration) ? nothing :
            Interfaces._nonnegative(concentration,ChemUnits.conc,"$species reservoir concentration")
        a = isnothing(activity) ? nothing :
            Interfaces._nonnegative(activity,u"1","$species reservoir activity")
        new(Symbol(species),c,a)
    end
end

"""
    PartialMolarVolume(volumes; background=0.)

Give a positive constant in m³/mol for each dynamic species by name.
The optional untracked background in m³ can be a function of time in seconds.
"""
struct PartialMolarVolume{B}
    volumes::Dict{Symbol,Float64}
    background::B
    function PartialMolarVolume(volumes; background=0.)
        table = Dict(Symbol(k)=>Interfaces._positive(v,u"m^3/mol","$k partial molar volume")
                     for (k,v) in pairs(volumes))
        length(table) == length(volumes) || throw(ArgumentError("duplicate partial molar volume"))
        bg = background isa Function ? background :
            Interfaces._nonnegative(background,ChemUnits.vol,"background volume")
        new{typeof(bg)}(table,bg)
    end
end

"Prescribe pressure in Pa with a number or a function of time in seconds."
struct FixedPressure{P}
    value::P
    function FixedPressure(value)
        p = value isa Function ? value : Interfaces._positive(value,ChemUnits.press,"fixed pressure")
        new{typeof(p)}(p)
    end
end

"Use the current pressure of the named gas instance."
struct SharedPressure
    instance::Symbol
end

struct _GasEOS end
struct _RemainingVolume
    total::Float64
end

struct _BulkPlan
    instance::Symbol
    phase::Symbol
    volume::Union{Float64,Function,PartialMolarVolume,_GasEOS,_RemainingVolume}
    pressure::Union{Nothing,FixedPressure,SharedPressure,_GasEOS}
    initial_volume::Union{Nothing,Float64}
    minimum::Union{Nothing,Float64}
    solvent::Union{Nothing,Dynamic,Reservoir,Implicit}
    reservoir::Union{Nothing,SpeciesID}
    concentration::Union{Nothing,Float64}
    prefix::String
end

struct _BulkGeometry
    plans::Dict{Symbol,_BulkPlan}
    gas::Union{Symbol,Nothing}
    ref::Float64
    normalized::Bool
end

_bulk_geometry(sys) = ModelingToolkit.getmetadata(sys,_BulkGeometry,nothing)
_volume_name(plan) = Symbol(plan.prefix,:V)
_pressure_name(plan,geom) = geom.gas === plan.instance ? :P : Symbol(plan.prefix,:P)
_exchange_name(plan) = Symbol(plan.prefix,:exchange)
_supply_name(plan) = Symbol(plan.prefix,:supply)

function _solvent_data(id, def, solvent)
    isnothing(solvent) && return nothing,nothing
    def isa Mechanism && throw(ArgumentError("$id gas cannot declare a solvent"))
    solvent isa Union{Dynamic,Reservoir,Implicit} || throw(ArgumentError("$id unknown solvent $solvent"))
    i = findfirst(sp -> Symbol(sp.name) === solvent.species, def.species)
    if solvent isa Implicit
        isnothing(i) || throw(ArgumentError("$id implicit solvent $(solvent.species) cannot be explicit"))
        return nothing,nothing
    end
    isnothing(i) && throw(ArgumentError("$id unknown solvent species $(solvent.species)"))
    solvent isa Dynamic && return nothing,nothing
    length(def.species) > 1 || throw(ArgumentError("$id reservoir requires a dynamic species"))
    c = solvent.concentration
    if isnothing(c)
        isnothing(def.standard_concentration) &&
            throw(ArgumentError("$id reservoir activity requires standard_concentration"))
        c = def.standard_concentration*solvent.activity
    end
    isfinite(c) || throw(ArgumentError("$id nonfinite reservoir concentration"))
    return def.species[i].id,c
end

function _bulk_geometry(m, instances, volume, reference_volume, total_volume, constraint)
    ref = Interfaces._positive(something(reference_volume,1.), ChemUnits.vol, "reference_volume")
    single = length(instances) == 1
    !single && !isnothing(volume) && throw(ArgumentError("specify volume separately for each instance"))
    gas = String(first(instances).phase) == m.gas_id ? first(instances).id : nothing
    total = isnothing(total_volume) ? nothing :
        Interfaces._positive(total_volume,ChemUnits.vol,"total_volume")
    !isnothing(total) && isnothing(gas) && throw(ArgumentError("total_volume requires a gas instance"))
    normalized = false
    plans = Dict{Symbol,_BulkPlan}()
    reserved = Set(Symbol(sp.name) for inst in instances for sp in species(m; phase=inst.phase))
    for (i,inst) in enumerate(instances)
        (; id,phase,state) = inst
        def = _definition(m,phase)
        isgas = id === gas
        solvent = get(state,:solvent,nothing)
        reservoir, c = _solvent_data(id,def,solvent)
        pressure = get(state,:pressure,nothing)
        if pressure isa SharedPressure
            !isgas && pressure.instance === gas ||
                throw(ArgumentError("$id shared pressure requires the gas instance, got $(pressure.instance)"))
        elseif !(pressure isa FixedPressure)
            pressure = isgas ? _GasEOS() : nothing
        end
        eos_volume = isgas && pressure isa FixedPressure
        count(identity, (!isnothing(volume),haskey(state,:volume),haskey(state,:volume_ratio),
                         isgas && !isnothing(total),eos_volume)) <= 1 ||
            throw(ArgumentError("$id conflicting volume, total_volume or pressure constraints"))
        source = if isgas && !isnothing(total)
            _RemainingVolume(total)
        elseif eos_volume
            _GasEOS()
        elseif haskey(state,:volume_ratio)
            normalized |= isnothing(reference_volume)
            ref*Interfaces._positive(state.volume_ratio,u"1","$id volume_ratio")
        elseif haskey(state,:volume) || !isnothing(volume)
            get(state,:volume,volume)
        elseif single
            normalized = isnothing(reference_volume)
            ref
        else
            throw(ArgumentError("$id requires a volume source in a multi-instance batch"))
        end
        if source isa PartialMolarVolume
            isgas && throw(ArgumentError("$id gas cannot use partial molar volume"))
            names = Set(Symbol(sp.name) for sp in def.species if sp.id != reservoir)
            names == keys(source.volumes) ||
                throw(ArgumentError("$id partial molar volume requires exactly the dynamic species $names"))
            if solvent isa Union{Implicit,Reservoir} && source.background isa Real && source.background <= 0
                throw(ArgumentError("$id untracked solvent requires positive background volume"))
            end
        elseif !(source isa Union{Function,_GasEOS,_RemainingVolume})
            source = Interfaces._positive(source,ChemUnits.vol,"$id volume")
        end
        constraint === :constant_volume && !(source isa Float64) &&
            throw(ArgumentError("$id variable volume conflicts with constant_volume"))
        v0 = haskey(state,:initial_volume) ?
            Interfaces._positive(state.initial_volume,ChemUnits.vol,"$id initial_volume") : nothing
        vmin = haskey(state,:volume_min) ?
            Interfaces._positive(state.volume_min,ChemUnits.vol,"$id volume_min") : nothing
        prefix = "bulk_$(i)_"
        while Symbol(prefix,:supply) in reserved
            prefix = "raw_" * prefix
        end
        plans[id] = _BulkPlan(id,phase,source,pressure,v0,vmin,solvent,reservoir,c,prefix)
    end
    return _BulkGeometry(plans,gas,ref,normalized)
end

_at_time(f::Function,t) = f(t)
_at_time(x::Real,t) = x

_complete(plan) = !(plan.solvent isa Union{Implicit,Reservoir})
_valid_background(plan,x) = isfinite(x) && (_complete(plan) ? x >= 0 : x > 0)

function _local_volume(model::PartialMolarVolume,t,n)
    return _at_time(model.background,t) + sum(v*n[k] for (k,v) in model.volumes)
end
_local_volume(f::Function,t,n) = applicable(f,t) ? f(t) : f(t,n)
_local_volume(v::Float64,t,n) = v

function _volume_expression(plan,t,nvar,def,bindings)
    if plan.volume isa Float64
        V = _attach_unit(only(@parameters ($(_volume_name(plan)))), ChemUnits.vol)
        push!(bindings,V=>plan.volume)
        return V
    end
    amounts = (; (Symbol(s.name)=>_si_value(nvar[s.id],:SI_mol,ChemUnits.mol)
                  for s in def.species if haskey(nvar,s.id))...)
    value = try
        _local_volume(plan.volume,_si_value(t,:SI_time,u"s"),amounts)
    catch err
        throw(ArgumentError("$(plan.instance) volume needs a symbolic function of (t) or (t, amounts): $(sprint(showerror,err))"))
    end
    return value * rate_param(:SI_volume,1.,ChemUnits.vol)
end

import SciMLBase

struct _VolumeStop{F}
    instance::Symbol
    evaluate::F
    records::WeakKeyDict
end

function (stop::_VolumeStop)(integrator)
    V = stop.evaluate(integrator.u,integrator.p,integrator.t)
    stop.records[integrator.sol.stats] = (; instance=stop.instance, time=integrator.t,
                                           volume=V, reason=:volume_min)
    SciMLBase.terminate!(integrator)
end

function _bulk_domain(sys,geom,slots,tol,callback)
    monitors = Any[]
    events = Any[]
    backgrounds = _BulkPlan[]
    for (id,plan) in geom.plans
        if plan.volume isa PartialMolarVolume && plan.volume.background isa Function
            push!(backgrounds,plan)
        end
        names = Symbol[]
        plan.volume isa Float64 || push!(names,_volume_name(plan))
        isnothing(plan.pressure) || push!(names,_pressure_name(plan,geom))
        for name in names
            evaluate = SciMLBase.SymbolicIndexingInterface.observed(sys,getproperty(sys,name))
            push!(monitors,evaluate)
            if name == _volume_name(plan) && !isnothing(plan.minimum)
                condition = (u,t,integrator) -> evaluate(u,integrator.p,t)/plan.minimum-1
                stop = _VolumeStop(id,evaluate,WeakKeyDict())
                push!(events,ContinuousCallback(condition,nothing,stop;
                                                save_positions=(true,false)))
            end
        end
    end
    function invalid(u,p,t)
        all(isfinite,u) || return true
        any(s -> u[s.index] < -tol[s.index],slots) && return true
        for plan in backgrounds
            _valid_background(plan,plan.volume.background(t)) || return true
        end
        for f in monitors
            x = f(u,p,t)
            isfinite(x) && x > 0 || return true
        end
        return false
    end
    isnothing(callback) || push!(events,callback)
    return isempty(events) ? (; isoutofdomain=invalid) :
           (; isoutofdomain=invalid,callback=CallbackSet(events...))
end
