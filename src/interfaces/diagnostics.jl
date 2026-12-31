function diagnostics(model::InterfaceSystem, u::AbstractVector, t;
                     instance_id::Symbol, gas::GasRef, temperature)
    T = _positive(temperature, u"K", "temperature")
    inst = only(inst for inst in model.instances if inst.id === instance_id)
    chem = inst.interface
    gas in chem.refs || throw(ArgumentError("$instance_id does not use $(_id(gas))"))
    a = inst.area_per_volume
    c = Dict{SpeciesRef,Float64}()
    for ref in chem.refs
        c[ref] = if ref isa Gas
            u[state_index(model.sys, ref.species.name)]
        elseif ref isa Bath
            ref.concentration
        else
            u[state_index(model, inst.id, ref)]
        end
    end
    θ = Dict(ref => _sites(ref) * c[ref] / _capacity(inst) for ref in chem.refs if ref isa SurfaceRef)
    residual = chem.surface === nothing ? missing :
        sum(_sites(ref) * c[ref] for ref in keys(θ)) - _capacity(inst)
    relevant = filter(s -> !iszero(get(s.rx.net, gas, 0.0)), _progress(inst, c, T, false))
    steps = map(relevant) do step
        (; rx, j, R) = step
        νR = Dict(ref => ν * R for (ref, ν) in rx.net)
        exchange = Dict(ref => x for (ref, x) in νR if ref isa Bath)
        law = rx.law
        gamma = law isa Uptake && !(law.capture isa Velocity) ? law.capture.value : missing
        sticking = law isa Sticking ? law.probability : missing
        k = law isa Desorption ? law.k : missing
        (; rx.source_id, step_id=rx.id, interface_id=chem.id, instance_id, gas_id=_id(gas),
           t, a, j, R, νR, exchange, gamma, sticking, k)
    end
    net = -sum((s.νR[gas] for s in steps); init=0.0)
    species = gas isa Bath ? gas.gas.species : gas.species
    gamma_net = iszero(a) || iszero(c[gas]) || isnan(species.molecular_weight) ? missing :
        net / (a * _collision_factor(gas) * sqrt(T) * c[gas])
    return (; steps, coverages=θ, site_residual=residual, net, gamma_net)
end
