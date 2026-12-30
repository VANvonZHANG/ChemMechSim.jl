function _step_diagnostic(step, inst, gas, t)
    (; rx, view, j, R) = step
    law = rx.law
    νR = Dict(ref => ν * R for (ref, ν) in rx.net)
    exchange = Dict(ref => x for (ref, x) in νR if ref isa Bath)
    external = isnothing(rx.ledger) ? Dict{Symbol,Float64}() :
        isnothing(rx.ledger.external) ? missing :
        Dict(name => ν * R for (name, ν) in rx.ledger.external)
    gamma = law isa Uptake && !(law.capture isa Velocity) ? law.capture.value : missing
    sticking = law isa Sticking ? law.probability : missing
    hit = law isa DirectHit ? law.probability : missing
    velocity = law isa Uptake ?
        _speed(law, view.temperature, view.prefix) * view.film_factor : missing
    k = if law isa Union{Desorption,SurfaceMassAction,Coefficient}
        _coefficient(law, view)
    elseif law isa Uptake
        _weight(rx) * view.area * velocity
    else
        missing
    end
    return (; rx.source_id, rx.path_id, rx.branch_weight, step_id=rx.id,
            interface_id=inst.interface.id, instance_id=inst.id, gas_id=_id(gas),
            t, a=view.area, j, R, νR, exchange, external, rx.ledger, gamma, sticking,
            hit, velocity, k)
end

function _check_inputs(model, inputs)
    allowed = Set{Symbol}()
    for inst in model.instances
        for rx in inst.interface.reactions
            law = rx.law
            if isnothing(inst.interface.surface) && rate_basis(law) === :area
                push!(allowed, interface_parameter(inst, :area))
            end
            field = if law isa Uptake && law.capture isa Velocity
                :velocity
            elseif law isa Desorption
                :desorption
            elseif law isa Coefficient
                :coefficient
            elseif law isa AreaFlux
                :flux
            elseif law isa VolumeRate
                :rate
            else
                continue
            end
            push!(allowed, interface_parameter(inst, field; step_id=rx.id))
        end
    end
    for (name, value) in inputs
        name in allowed || throw(ArgumentError("unknown or fixed interface input $name"))
        value isa Real && isfinite(value) && value >= 0 ||
            throw(ArgumentError("$name expects a finite, nonnegative SI value"))
    end
end

function _instance_diagnostic(model, inst, u, gas, t, T, source_id, inputs)
    chem = inst.interface
    c = Dict{SpeciesRef,Float64}()
    for ref in chem.refs
        c[ref] = if ref isa Gas
            u[state_index(model.sys, ref.species.name)]
        elseif ref isa Bath
            ref.concentration
        elseif ref isa Vacancy && model.site_balance === :eliminate
            max(0.0, vacancy_concentration(model, inst.id, u))
        else
            u[state_index(model, inst.id, ref)]
        end
    end
    θ = Dict(ref => _sites(ref) * c[ref] / _capacity(inst) for ref in chem.refs if ref isa SurfaceRef)
    residual = chem.surface === nothing ? missing :
        sum(_sites(ref) * c[ref] for ref in keys(θ)) - _capacity(inst)
    steps = [_step_diagnostic(s, inst, gas, t) for s in _progress(inst, c, T, false, inputs)
             if !iszero(get(s.rx.net, gas, 0.0)) &&
                (isnothing(source_id) || s.rx.source_id === source_id)]
    net = -sum((s.νR[gas] for s in steps); init=0.0)
    species = gas isa Bath ? gas.gas.species : gas.species
    mass = species.molecular_weight
    a = isempty(steps) ? inst.area_per_volume : first(steps).a
    gamma_net = if a > 0 && c[gas] > 0 && isfinite(mass) && mass > 0 &&
                   all(s -> !ismissing(s.j), steps)
        net / (a * _collision_factor(gas) * sqrt(T) * c[gas])
    else
        missing
    end
    return (; steps, coverages=θ, site_residual=residual, net, gamma_net)
end

"Inspect a gas on one instance or across a source. Local inventories remain instance-qualified."
function diagnostics(model::InterfaceSystem, u::AbstractVector, t;
                     instance_id=nothing, source_id=nothing, gas::GasRef, temperature=nothing,
                     inputs=nothing)
    if model.energy === :adiabatic
        isnothing(temperature) || throw(ArgumentError("adiabatic diagnostics read temperature from the state"))
        temperature = u[state_index(model.sys, "T")]
    end
    T = _positive(temperature, u"K", "temperature")
    isnothing(inputs) || _check_inputs(model, inputs)
    isnothing(instance_id) && isnothing(source_id) &&
        throw(ArgumentError("specify instance_id or source_id"))
    parts = Dict(inst.id => _instance_diagnostic(model, inst, u, gas, t, T, source_id, inputs)
                 for inst in model.instances
                 if (isnothing(instance_id) || inst.id === instance_id) && gas in inst.interface.refs &&
                    (isnothing(source_id) || any(rx -> rx.source_id === source_id, inst.interface.reactions)))
    isempty(parts) && throw(ArgumentError("no matching interface for $(_id(gas))"))
    !isnothing(instance_id) && return parts[instance_id]
    steps = [s for inst in model.instances if haskey(parts, inst.id) for s in parts[inst.id].steps]
    νR = Dict{Union{GasRef,Tuple{Symbol,LocalRef}},Float64}()
    external = Dict{Symbol,Float64}()
    for step in steps
        for (ref, rate) in step.νR
            key = ref isa LocalRef ? (step.instance_id, ref) : ref
            νR[key] = get(νR, key, 0.0) + rate
        end
        if ismissing(step.external)
            external = missing
        elseif !ismissing(external)
            for (name, rate) in step.external
                external[name] = get(external, name, 0.0) + rate
            end
        end
    end
    return (; source_id, steps, instances=parts, νR, external, net=-get(νR, gas, 0.0))
end
