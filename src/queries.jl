using SciMLBase: AbstractODESolution, get_saved_subsystem
function state_layout(sol::AbstractODESolution)
    isnothing(get_saved_subsystem(sol)) ||
        throw(ArgumentError("physical queries require complete solver states, omit save_idxs"))
    return state_layout(sol.prob.f.sys)
end

_matches_instance(s, phase, instance) =
    (isnothing(phase) || s.phase == Symbol(phase)) &&
    (isnothing(instance) || s.instance == Symbol(instance))

function _select(layout, name; phase=nothing, instance=nothing, kinds=nothing)
    key = String(name)
    matches = [s for s in Iterators.flatten((layout.slots, layout.vacancies))
               if s.species == key && _matches_instance(s, phase, instance) &&
                  (isnothing(kinds) || s.kind in kinds)]
    isempty(matches) && throw(ArgumentError("no matching $name for phase=$phase, instance=$instance"))
    length(matches) == 1 || throw(ArgumentError("ambiguous $name, specify phase and instance"))
    return only(matches)
end

function _amount(layout, s, u)
    s.index != 0 && return u[s.index]
    return s.capacity - sum(a.sites*u[a.index] for a in layout.slots
                            if a.kind === :surface && a.instance == s.instance; init=0.0)
end

function _series(f, sol, t)
    isnothing(t) && return map(f, sol.u)
    return f(sol(t))
end

"Species amount in mol at saved times or at a single time `t`."
function amount(sol, name; phase=nothing, instance=nothing, t=nothing)
    layout = state_layout(sol)
    s = _select(layout, name; phase, instance)
    return _series(u -> _amount(layout,s,u), sol, t)
end

"Reference inventory in mol/m³. Accepts the same selectors as `amount`."
inventory(sol, name; kwargs...) = amount(sol, name; kwargs...) ./ state_layout(sol).reference_volume

"Bulk volume in m³ at saved times or at `t`. At constant pressure the gas EOS sets V."
function volume(sol; phase=nothing, instance=nothing, t=nothing)
    layout = state_layout(sol)
    fixed = if isempty(layout.bulk_volumes)
        !isempty(layout.gas) && _matches_instance(first(values(layout.gas)), phase, instance) ||
            throw(ArgumentError("no gas volume for phase=$phase, instance=$instance"))
        layout.volume
    else
        ids = Set(s.instance for s in layout.slots
                  if s.kind in (:gas, :bulk) && _matches_instance(s, phase, instance))
        isempty(ids) && throw(ArgumentError("no bulk volume for phase=$phase, instance=$instance"))
        length(ids) == 1 || throw(ArgumentError("ambiguous volume, specify a bulk instance"))
        id = only(ids)
        if isnothing(layout.bulk_volumes[id])
            plan = _bulk_geometry(sol.prob.f.sys).plans[id]
            return _observed_value(sol,_volume_name(plan),t)
        end
        layout.bulk_volumes[id]
    end
    if isnothing(fixed)
        V = sol.prob.f.sys.V
        return isnothing(t) ? sol[V] : sol(t; idxs=V)
    end
    return isnothing(t) ? fill(fixed, length(sol.t)) : fixed
end

"Local bulk concentration in mol/m³ or surface density in mol/m²."
function concentration(sol, name; phase=nothing, instance=nothing, t=nothing)
    layout = state_layout(sol)
    geom = _bulk_geometry(sol.prob.f.sys)
    if !isnothing(geom)
        fixed = [p for p in values(geom.plans) if _matches_instance(p,phase,instance) &&
                 p.solvent isa Reservoir && p.solvent.species === Symbol(name)]
        if !isempty(fixed)
            length(fixed) == 1 && !any(s -> s.species == String(name) &&
                _matches_instance(s,phase,instance),layout.slots) ||
                throw(ArgumentError("ambiguous $name, specify an instance"))
            c = only(fixed).concentration
            return isnothing(t) ? fill(c,length(sol.t)) : c
        end
    end
    s = _select(layout, name; phase, instance)
    s.kind === :inventory && throw(ArgumentError("use inventory for a finite reservoir"))
    scale = if s.kind === :surface
        s.area
    elseif !isnothing(geom) || (s.kind === :gas && isnothing(layout.volume))
        volume(sol; instance=s.instance, t)
    else
        _scale(layout, s)
    end
    return _series(u -> _amount(layout,s,u), sol, t) ./ scale
end

"Occupied fraction of a surface site pool, including reconstructed vacancies."
function coverage(sol::AbstractODESolution, name; phase=nothing, instance=nothing, t=nothing)
    layout = state_layout(sol)
    s = _select(layout, name; phase, instance, kinds=(:surface,))
    return _series(u -> s.sites*_amount(layout,s,u)/s.capacity, sol, t)
end

function _fraction(sol, name, by_mass; phase=nothing, instance=nothing, t=nothing)
    layout = state_layout(sol)
    s = _select(layout, name; phase, instance, kinds=(:gas, :bulk))
    geom = _bulk_geometry(sol.prob.f.sys)
    if !isnothing(geom) && !_complete(geom.plans[s.instance])
        throw(ArgumentError("$(s.instance) fractions require complete composition"))
    end
    members = s.kind === :gas ? values(layout.gas) :
        [a for a in layout.slots if a.kind === :bulk && a.instance === s.instance]
    weight(x) = by_mass ? x.weight : 1.0
    all(x -> isfinite(weight(x)) && weight(x) > 0, members) ||
        throw(ArgumentError("$(s.instance) mass fractions require positive molecular weights"))
    return _series(sol, t) do u
        total = sum(weight(a)*u[a.index] for a in members)
        isfinite(total) && total > 0 || throw(ArgumentError("$(s.instance) fractions require a finite positive total"))
        weight(s)*u[s.index]/total
    end
end

"Mole fraction within one bulk instance at saved times or at `t`."
mole_fraction(sol, name; kwargs...) = _fraction(sol, name, false; kwargs...)

"Mass fraction within one bulk instance at saved times or at `t`."
mass_fraction(sol, name; kwargs...) = _fraction(sol, name, true; kwargs...)

function _observed_value(sol,name,t)
    v = getproperty(sol.prob.f.sys,name)
    return isnothing(t) ? sol[v] : sol(t;idxs=v)
end

function _selected_plan(sol,phase,instance)
    state_layout(sol)
    geom = _bulk_geometry(sol.prob.f.sys)
    isnothing(geom) && throw(ArgumentError("expected a bulk installation"))
    matches = [p for p in values(geom.plans) if _matches_instance(p,phase,instance)]
    length(matches) == 1 || throw(ArgumentError("specify a unique bulk instance, got phase=$phase, instance=$instance"))
    return only(matches),geom
end

"Current pressure in Pa of a bulk installation at saved times or at `t`."
function pressure(sol; phase=nothing,instance=nothing,t=nothing)
    plan,geom = _selected_plan(sol,phase,instance)
    isnothing(plan.pressure) && throw(ArgumentError("$(plan.instance) has no current pressure model"))
    return _observed_value(sol,_pressure_name(plan,geom),t)
end

"Solvent supply rate in mol/s and cumulative supply in mol. Positive values enter the system."
function reservoir_exchange(sol; phase=nothing,instance=nothing,t=nothing)
    plan,_ = _selected_plan(sol,phase,instance)
    isnothing(plan.reservoir) && throw(ArgumentError("$(plan.instance) has no solvent reservoir"))
    return (; rate=_observed_value(sol,_exchange_name(plan),t),
            cumulative=_observed_value(sol,_supply_name(plan),t))
end

"Return the instance, time in s, volume in m³ and reason for a minimum-volume stop, or nothing."
function volume_event(sol)
    sol.retcode == ReturnCode.Terminated || return nothing
    set = get(sol.prob.kwargs,:callback,nothing)
    set isa CallbackSet || return nothing
    for cb in set.continuous_callbacks
        cb.affect_neg! isa _VolumeStop || continue
        event = get(cb.affect_neg!.records,sol.stats,nothing)
        isnothing(event) || return event
    end
    return nothing
end
