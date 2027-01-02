using SciMLBase: AbstractODESolution, get_saved_subsystem
function state_layout(sol::AbstractODESolution)
    isnothing(get_saved_subsystem(sol)) ||
        throw(ArgumentError("physical queries require complete solver states, omit save_idxs"))
    return state_layout(sol.prob.f.sys)
end

function _select(layout, name; phase=nothing, instance=nothing, kind=nothing)
    matches = [s for s in Iterators.flatten((layout.slots, layout.vacancies))
               if s.species == String(name) && (isnothing(phase) || s.phase == Symbol(phase)) &&
                  (isnothing(instance) || s.instance == Symbol(instance)) &&
                  (isnothing(kind) || s.kind == kind)]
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

"Gas volume in m³ at saved times or at `t`. At constant pressure the EOS sets V."
function volume(sol; phase=nothing, instance=nothing, t=nothing)
    layout = state_layout(sol)
    gas = first(values(layout.gas))
    _select(layout, gas.species; phase, instance, kind=:gas)
    if isnothing(layout.volume)
        V = sol.prob.f.sys.V
        return isnothing(t) ? sol[V] : sol(t; idxs=V)
    end
    return isnothing(t) ? fill(layout.volume, length(sol.t)) : layout.volume
end

"Local gas concentration in mol/m³ or surface density in mol/m²."
function concentration(sol, name; phase=nothing, instance=nothing, t=nothing)
    layout = state_layout(sol)
    s = _select(layout, name; phase, instance)
    s.kind === :inventory && throw(ArgumentError("use inventory for a finite reservoir"))
    scale = s.kind === :surface ? s.area : volume(sol; phase, instance, t)
    return _series(u -> _amount(layout,s,u), sol, t) ./ scale
end

"Occupied fraction of a surface site pool, including reconstructed vacancies."
function coverage(sol::AbstractODESolution, name; phase=nothing, instance=nothing, t=nothing)
    layout = state_layout(sol)
    s = _select(layout, name; phase, instance, kind=:surface)
    return _series(u -> s.sites*_amount(layout,s,u)/s.capacity, sol, t)
end

function _fraction(sol, name, by_mass; phase=nothing, instance=nothing, t=nothing)
    layout = state_layout(sol)
    s = _select(layout, name; phase, instance, kind=:gas)
    weight(x) = by_mass ? x.weight : 1.0
    all(x -> isfinite(weight(x)) && weight(x) > 0, values(layout.gas)) ||
        throw(ArgumentError("mass fractions require positive molecular weights"))
    return _series(sol, t) do u
        total = sum(weight(a)*u[a.index] for a in values(layout.gas))
        total > 0 || throw(ArgumentError("fractions require a positive total"))
        weight(s)*u[s.index]/total
    end
end

"Gas mole fraction at saved times or at `t`."
mole_fraction(sol, name; kwargs...) = _fraction(sol, name, false; kwargs...)

"Gas mass fraction at saved times or at `t`."
mass_fraction(sol, name; kwargs...) = _fraction(sol, name, true; kwargs...)
