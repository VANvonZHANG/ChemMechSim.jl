"""
    BulkRate(name, parameters; rate_type_handlers)

Resolve a local rate coefficient from an explicit registry. The handler returns
a named tuple with `dependencies`, `unit`, `basis=:concentration`,
`derivatives=:symbolic` and `evaluate`. Dependencies are `:T`, `:P` or
local species IDs. The function receives their SI values in that order.
"""
struct BulkRate{H} <: AbstractKinetics
    handler::H
    function BulkRate(name, parameters; rate_type_handlers)
        h = _bulk_handler(rate_type_handlers, name, parameters, :concentration)
        new{typeof(h)}(h)
    end
end

"""
    BulkThermo(name, parameters; thermo_type_handlers)

Resolve a standard chemical potential in J/mol. The contract matches
`BulkRate` with `basis=:standard` and dependencies drawn from `:T` and `:P`.
"""
struct BulkThermo{H} <: ThermoModel
    handler::H
    function BulkThermo(name, parameters; thermo_type_handlers)
        h = _bulk_handler(thermo_type_handlers, name, parameters, :standard)
        all(d -> d in (:T,:P), h.dependencies) ||
            throw(ArgumentError("$name standard potential only accepts T and P dependencies"))
        _check_handler_unit(h, ChemUnits.molenergy, name)
        new{typeof(h)}(h)
    end
end

function _bulk_handler(handlers, name, parameters, basis)
    matches = [f for (key,f) in pairs(handlers) if Symbol(key) == Symbol(name)]
    length(matches) == 1 || throw(ArgumentError("expected one registered handler for $name"))
    h = only(matches)(parameters)
    for field in (:dependencies, :unit, :basis, :derivatives, :evaluate)
        hasproperty(h, field) || throw(ArgumentError("$name handler missing $field"))
    end
    h.basis === basis || throw(ArgumentError("$name requires basis $basis"))
    h.derivatives === :symbolic || throw(ArgumentError("$name requires symbolic derivatives"))
    allunique(h.dependencies) || throw(ArgumentError("$name has duplicate dependencies"))
    return h
end

function _check_handler_unit(h, expected, label)
    h.unit isa DynamicQuantities.AbstractQuantity && h.unit == expected ||
        throw(ArgumentError("$label handler requires SI unit $expected"))
end

function _evaluate_handler(h, T, P, c)
    args = map(h.dependencies) do dep
        dep === :T && return T
        if dep === :P
            isnothing(P) && throw(ArgumentError("missing pressure for handler dependency P"))
            return P
        end
        return c[dep]
    end
    return h.evaluate(args...)
end

function _given_kc(policy, rx, T, c0, label)
    dnu = _delta_nu(rx)
    activity = policy.basis === :activity
    activity && isnothing(c0) &&
        throw(ArgumentError("$label activity equilibrium needs standard_concentration"))
    value = policy.value isa Number ? policy.value : policy.value(T)
    unit = activity ? u"1" : ChemUnits.conc^dnu
    k = try
        canonical(value, unit)
    catch err
        throw(ArgumentError("$label equilibrium constant has wrong units, expected $unit ($(sprint(showerror,err)))"))
    end
    return activity ? k * c0^dnu : k
end

_standard_concentration(m::Mechanism,T) = m.reference_pressure / (m.gas_constant*T)
_standard_concentration(def::_BulkDefinition,T) = def.standard_concentration

function _thermo_kc(m, def, rx, T, P)
    c0 = _standard_concentration(def,T)
    isnothing(c0) && return nothing
    g = 0.
    for (side,sign) in ((rx.products,1), (rx.reactants,-1)), (id,nu) in side
        th = species_by_id(def,id).thermo
        isnothing(th) && return nothing
        if th isa BulkThermo
            isnothing(P) && :P in th.handler.dependencies && return nothing
            gi = _evaluate_handler(th.handler,T,P,nothing) / (m.gas_constant*T)
        else
            gi = g_over_RT(th,T)
        end
        g += sign*nu*gi
    end
    return exp(-g)*c0^_delta_nu(rx)
end

function _check_equilibrium(m, def, rx, T, P, label)
    policy = rx.reverse_policy
    K = if policy isa EquilibriumReverse
        _given_kc(policy,rx,T,_standard_concentration(def,T),label)
    elseif policy isa ThermoReverse
        _thermo_kc(m,def,rx,T,P)
    else
        return nothing
    end
    isnothing(K) && throw(ArgumentError("$label reverse requires thermo data, standard_concentration and any required pressure"))
    K isa Num || (isfinite(K) && K > 0) ||
        throw(ArgumentError("$label equilibrium constant must be finite and positive, got $K"))
    return K
end

_has_bulk_rate(rx) = rx.kinetics isa BulkRate ||
    (rx.reverse_policy isa ExplicitReverse && rx.reverse_policy.rate isa BulkRate)
_has_bulk_thermo(def) = any(sp -> sp.thermo isa BulkThermo, def.species)
_uses_bulk_models(m) = _has_bulk_thermo(m) ||
    any(rx -> _has_bulk_rate(rx) || rx.reverse_policy isa EquilibriumReverse ||
              !isempty(rx.meta.reverse_orders), m.reactions)

function _check_bulk_network(m, def)
    gas = def === m
    ids = Set(sp.id for sp in def.species)
    for sp in def.species
        gas || sp.role === :dynamic || throw(ArgumentError("$(def.id) $(sp.name) requires a dynamic species"))
    end
    for (j, rx) in enumerate(def.reactions)
        label = "$(gas ? m.gas_id : def.id) reaction $j"
        rev = rx.reverse_policy
        gas && !isempty(m.gas_rows) && !(rev isa EquilibriumReverse) && continue
        rev isa Union{Irreversible,ExplicitReverse,ThermoReverse,EquilibriumReverse} ||
            throw(ArgumentError("$label unsupported reverse policy"))
        for side in (rx.reactants, rx.products), (id,x) in side
            id in ids && isfinite(x) && x > 0 ||
                throw(ArgumentError("$label invalid stoichiometry $id => $x"))
        end
        rx.reactants == rx.products && throw(ArgumentError("$label has zero net stoichiometry"))
        for (side,orders) in ((rx.reactants,rx.meta.orders), (rx.products,rx.meta.reverse_orders))
            for (id,x) in orders
                haskey(side,id) && isfinite(x) ||
                    throw(ArgumentError("$label invalid order $id => $x"))
            end
        end
        if rev isa Union{ThermoReverse,EquilibriumReverse}
            _compatible_orders(rx) || throw(ArgumentError("$label reverse orders must differ by stoichiometry"))
            if rev isa ThermoReverse
                for id in union(keys(rx.products),keys(rx.reactants))
                    sp = species_by_id(def,id)
                    isnothing(sp.thermo) && throw(ArgumentError("$label reverse needs thermo data for $(sp.name)"))
                end
            end
            if !gas && (rev isa ThermoReverse || rev.basis === :activity) && isnothing(def.standard_concentration)
                throw(ArgumentError("$label reverse needs standard_concentration"))
            end
            if rev isa EquilibriumReverse && rev.value isa Number
                _check_equilibrium(m, def, rx, 298.15, nothing, label)
            end
        end
        for (kin,order) in ((rx.kinetics,effective_order(rx)),
                            (rev isa ExplicitReverse ? rev.rate : nothing,sum(values(_reverse_powers(rx)))))
            isnothing(kin) && continue
            if kin isa ElementaryArrhenius
                all(isfinite, (kin.A,kin.b,kin.Ea)) && kin.A >= 0 ||
                    throw(ArgumentError("$label has invalid Arrhenius parameters"))
            elseif kin isa BulkRate
                _check_handler_unit(kin.handler, _k_unit(order,0.), label)
                all(d -> d in (:T,:P) || d in ids, kin.handler.dependencies) ||
                    throw(ArgumentError("$label unknown handler dependency"))
            elseif !gas
                throw(ArgumentError("$label requires ElementaryArrhenius or a registered BulkRate"))
            end
        end
    end
end

"""
    bulk_rates(mech, concentrations, T; phase=nothing, pressure=nothing)

Return kf, kr, Kc when used, and forward, reverse and net progress in
mol/(m³ s). Provide actual concentrations in phase declaration order.
For gas, a supplied pressure must agree with the ideal gas law.
"""
function bulk_rates(m::Mechanism, C::AbstractVector, T; phase=nothing, pressure=nothing)
    def = _definition(m,phase)
    def isa Union{Mechanism,_BulkDefinition} || throw(ArgumentError("expected a bulk phase"))
    _check_bulk_network(m,def)
    T = Interfaces._positive(T,ChemUnits.temp,"temperature")
    P = isnothing(pressure) ? nothing : Interfaces._positive(pressure,ChemUnits.press,"pressure")
    length(C) == length(def.species) || throw(ArgumentError("expected one concentration per species"))
    values_si = canonical.(C,Ref(ChemUnits.conc))
    all(x -> isfinite(x) && x >= 0, values_si) || throw(ArgumentError("invalid bulk concentrations"))
    if def === m
        _check_value(m.gas_id,"pressure",P,m.gas_constant*T*sum(values_si))
        return gas_rates(m,values_si,T)
    end
    c = Dict(s.id=>v for (s,v) in zip(def.species,values_si))
    k(kin) = kin isa BulkRate ? _evaluate_handler(kin.handler,T,P,c) : _numeric_k(kin,T,m.gas_constant,c)
    map(enumerate(def.reactions)) do (j,rx)
        rev = rx.reverse_policy
        K = _check_equilibrium(m,def,rx,T,P,"$(def.id) reaction $j")
        kf = k(rx.kinetics)
        kr = rev isa Irreversible ? 0. : rev isa ExplicitReverse ? k(rev.rate) : kf/K
        forward = kf*_mass_action(rate_powers(rx),c)
        reverse = rev isa Irreversible ? 0. : kr*_mass_action(_reverse_powers(rx),c)
        all(x -> isfinite(x) && x >= 0,(kf,kr,forward,reverse)) ||
            throw(ArgumentError("$(def.id) reaction $j invalid rate"))
        (; kf, kr, Kc=something(K,missing), forward, reverse, net=forward-reverse)
    end
end

_si_value(x, name, unit) = isnothing(x) ? nothing : x/rate_param(name,1.,unit)

function _handler_rate(kin::BulkRate, ctx, order, tag)
    c = Dict(i=>_si_value(v,:SI_concentration,ChemUnits.conc) for (i,v) in ctx.cvar)
    T = _si_value(ctx.T,:SI_temperature,ChemUnits.temp)
    P = _si_value(ctx.P,:SI_pressure,ChemUnits.press)
    k = _evaluate_handler(kin.handler,T,P,c)
    return k * rate_param(Symbol(:k_,ctx.j,tag,:_unit),1.,_k_unit(order,0.))
end

symbolic_kf(kin::BulkRate,ctx::RateCtx) = _handler_rate(kin,ctx,ctx.order,"")
needs_P(kin::BulkRate) = :P in kin.handler.dependencies

function _symbolic_kc(def,rx,ctx)
    T = _si_value(ctx.T,:SI_temperature,ChemUnits.temp)
    P = _si_value(ctx.P,:SI_pressure,ChemUnits.press)
    K = _check_equilibrium(ctx.mech,def,rx,T,P,"reaction $(ctx.j)")
    return K * rate_param(Symbol(:Kc_,ctx.j,:_unit),1.,ChemUnits.conc^_delta_nu(rx))
end


function _numeric_k(kin::BulkRate,T,R,c)
    P = R*T*sum(values(c))
    :P in kin.handler.dependencies && !(isfinite(P) && P > 0) &&
        throw(ArgumentError("gas rate requires positive pressure"))
    k = _evaluate_handler(kin.handler,T,P,c)
    isfinite(k) && k >= 0 || throw(ArgumentError("invalid gas rate $k"))
    return k
end

function _check_initial_handlers(m,def,u0,id,V,P)
    any(_has_bulk_rate,def.reactions) || return
    c = [u0[id,sp.name]/V for sp in def.species]
    bulk_rates(m,c,u0.temperature; phase=def === m ? m.gas_id : def.id, pressure=P)
end

cp_over_R(::BulkThermo, T::Real) = throw(ArgumentError("BulkThermo supplies only the standard Gibbs energy"))
h_over_RT(::BulkThermo, T::Real) = throw(ArgumentError("BulkThermo supplies only the standard Gibbs energy"))
s_over_R(::BulkThermo, T::Real) = throw(ArgumentError("BulkThermo supplies only the standard Gibbs energy"))
