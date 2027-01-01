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
    basis = rate_basis(law)
    factor = basis === :area ? view.area : 1.0
    gas_id = isnothing(gas) ? missing : _id(gas)
    diagnostic = (; rx.source_id, rx.path_id, rx.branch_weight, step_id=rx.id,
                  interface_id=inst.interface.id, instance_id=inst.id, gas_id,
                  t, a=view.area, j, R, νR, exchange, external, rx.ledger, gamma, sticking,
                  hit, velocity, k, basis, factor, view.radius, view.number_density)
    return law isa SurfaceArrhenius ? merge(diagnostic, step.terms, (; k=step.terms.kf)) : diagnostic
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

function _local_concentrations(model, inst, u)
    layout = ChemMechSim.state_layout(model)
    c = Dict{SpeciesRef,Float64}()
    for ref in inst.interface.refs
        c[ref] = if ref isa Gas
            u[layout.gas[ref.species.name].index] / layout.volume
        elseif ref isa Bath
            ref.concentration
        elseif ref isa Vacancy && model.site_balance === :eliminate
            free = vacancy_concentration(model, inst.id, u)
            isnothing(ref.phase.definition) ? max(0.0, free) : free
        else
            u[state_index(model, inst.id, ref)] / layout.reference_volume
        end
    end
    return c
end

function _instance_diagnostic(model, inst, u, gas, t, T, source_id, inputs)
    chem = inst.interface
    c = _local_concentrations(model, inst, u)
    θ = Dict(ref => _sites(ref) * c[ref] / _capacity(inst) for ref in chem.refs if ref isa SurfaceRef)
    residual = chem.surface === nothing ? missing :
        sum(_sites(ref) * c[ref] for ref in keys(θ)) - _capacity(inst)
    steps = [_step_diagnostic(s, inst, gas, t) for s in _progress(inst, c, T, false, inputs)
             if (isnothing(gas) || !iszero(get(s.rx.net, gas, 0.0))) &&
                (isnothing(source_id) || s.rx.source_id === source_id)]
    isnothing(gas) && return (; steps, coverages=θ, site_residual=residual, net=missing, gamma_net=missing)
    net = -sum((s.νR[gas] for s in steps); init=0.0)
    species = gas isa Bath ? gas.gas.species : gas.species
    mass = species.molecular_weight
    a = isempty(steps) ? inst.area_per_volume : first(steps).a
    gamma_net = if a > 0 && c[gas] > 0 && isfinite(mass) && mass > 0 &&
                   all(s -> !ismissing(s.j), steps)
        R = !isnothing(chem.surface) && !isnothing(chem.surface.definition) ?
            model.air.mech.gas_constant : COLLISION_R
        net / (a * sqrt(R * T / (2π * mass)) * c[gas])
    else
        missing
    end
    return (; steps, coverages=θ, site_residual=residual, net, gamma_net)
end

function _diagnostic_temperature(model, u, temperature)
    if model.energy === :adiabatic
        isnothing(temperature) || throw(ArgumentError("adiabatic diagnostics read temperature from the state"))
        temperature = u[state_index(model.sys, "T")]
    end
    return _positive(temperature, u"K", "temperature")
end

function _surface_instance(model, id)
    i = findfirst(inst -> inst.id === id, model.instances)
    isnothing(i) && throw(ArgumentError("unknown interface instance $id"))
    inst = model.instances[i]
    isnothing(inst.interface.surface) && throw(ArgumentError("$id has no site pool"))
    return inst
end

"Site fractions in declaration order, including the vacancy if identified."
function surface_coverages(model::InterfaceSystem, id::Symbol, u)
    inst = _surface_instance(model, id)
    c = _local_concentrations(model, inst, u)
    return [_sites(ref) * c[ref] / _capacity(inst) for ref in inst.interface.refs if ref isa SurfaceRef]
end

"Imported rate coefficients and mol/(m² s) forward, reverse and net progress in source order."
function surface_rates(model::InterfaceSystem, id::Symbol, u; temperature=nothing)
    inst = _surface_instance(model, id)
    isnothing(inst.interface.surface.definition) &&
        throw(ArgumentError("surface_rates requires an imported surface, got $id"))
    T = _diagnostic_temperature(model, u, temperature)
    c = _local_concentrations(model, inst, u)
    return [step.terms for step in _progress(inst, c, T, false)]
end

"Inspect one instance or a gas across a source. Omit gas to include pure surface steps."
function diagnostics(model::InterfaceSystem, u::AbstractVector, t;
                     instance_id=nothing, source_id=nothing, gas::Union{GasRef,Nothing}=nothing,
                     temperature=nothing, inputs=nothing)
    T = _diagnostic_temperature(model, u, temperature)
    isnothing(inputs) || _check_inputs(model, inputs)
    isnothing(instance_id) && (isnothing(source_id) || isnothing(gas)) &&
        throw(ArgumentError("specify instance_id or a gas and source_id"))
    parts = Dict(inst.id => _instance_diagnostic(model, inst, u, gas, t, T, source_id, inputs)
                 for inst in model.instances
                 if (isnothing(instance_id) || inst.id === instance_id) &&
                    (isnothing(gas) || gas in inst.interface.refs) &&
                    (isnothing(source_id) || any(rx -> rx.source_id === source_id, inst.interface.reactions)))
    isempty(parts) && throw(ArgumentError("no matching interface for instance $instance_id and source $source_id"))
    layout = ChemMechSim.state_layout(model)
    geometry = (; layout.volume, layout.reference_volume, layout.normalized)
    !isnothing(instance_id) && return merge(parts[instance_id], geometry)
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
    return (; source_id, steps, instances=parts, νR, external, net=-get(νR, gas, 0.0), geometry...)
end
