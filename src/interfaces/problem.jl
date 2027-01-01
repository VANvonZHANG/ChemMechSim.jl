_capacity(inst) = inst.area_per_volume * inst.interface.surface.site_density

function _surface_fractions(inst, fractions)
    refs = inst.interface.refs
    declared = Dict(_id(r) => r for r in refs if r isa SurfaceRef)
    θ = Dict{SurfaceRef,Float64}()
    for (key, value) in fractions
        ref = key isa Union{Symbol,AbstractString} ? get(declared, Symbol(key), nothing) : key
        ref isa SurfaceRef && ref in refs && !haskey(θ, ref) ||
            throw(ArgumentError("$(inst.id) coverages has unknown or duplicate species $key"))
        θ[ref] = _probability(value, "$(inst.id) coverage $(_id(ref))")
    end
    surface = inst.interface.surface
    isnothing(surface) && return θ
    total = sum(values(θ))
    if _has_vacancy(surface) && !haskey(θ, Vacancy(surface)) && total <= 1
        θ[Vacancy(surface)] = 1 - total
    elseif !isapprox(total, 1; rtol=1e-12)
        throw(ArgumentError("$(inst.id) coverages sum to $total, expected 1. Specify vacancies to fill free sites"))
    end
    return θ
end

function initial_state(model::InterfaceSystem, gas_u0; coverages=Dict(), inventories=Dict())
    u0 = Dict(String(k) => _nonnegative(v, ChemUnits.conc, k) for (k, v) in gas_u0)
    length(u0) == length(gas_u0) &&
        Set(keys(u0)) == Set(sp.name for sp in model.air.mech.species) ||
        throw(ArgumentError("gas_u0 must give one concentration per gas species"))
    for id in Iterators.flatten((keys(coverages), keys(inventories)))
        any(inst -> inst.id === id, model.instances) ||
            throw(ArgumentError("unknown interface instance $id"))
    end
    for inst in model.instances
        θ = _surface_fractions(inst, get(coverages, inst.id, Dict()))
        inventory = get(inventories, inst.id, Dict())
        refs = inst.interface.refs
        for ref in keys(inventory)
            ref isa Inventory && ref in refs ||
                throw(ArgumentError("$(inst.id) invalid inventory"))
        end
        for ref in refs
            ref isa LocalRef || continue
            model.site_balance === :eliminate && ref isa Vacancy && continue
            name = String(_state_name(inst, ref))
            u0[name] = if ref isa Inventory
                _nonnegative(get(inventory, ref, 0.0), ChemUnits.conc, name)
            else
                _capacity(inst) * get(θ, ref, 0.0) / _sites(ref)
            end
        end
    end
    return u0
end

function _check_initial(model, u0)
    length(u0) == length(unknowns(model.sys)) &&
        all(s -> haskey(u0, s.input), ChemMechSim.state_layout(model).slots) ||
        throw(ArgumentError("use initial_state to initialize all gas and interface states"))
    for (key, value) in u0
        isfinite(value) && value >= 0 || throw(ArgumentError("$key requires a finite nonnegative initial value"))
    end
    for inst in model.instances
        inst.interface.surface === nothing && continue
        total = sum(_sites(r) * u0[String(_state_name(inst, r))]
                    for r in inst.interface.refs if r isa SurfaceRef &&
                        !(model.site_balance === :eliminate && r isa Vacancy); init=0.0)
        model.site_balance === :eliminate && total <= _capacity(inst) && continue
        isapprox(total, _capacity(inst); rtol=1e-12) ||
            throw(ArgumentError("$(inst.id) initial site inventory does not equal capacity"))
    end
end

function _heat_capacity(model)
    mech = model.air.mech
    gas = [(state_index(model.sys, sp.name), sp.thermo::ChemMechSim.ThermoModel) for sp in mech.species]
    return (u, T) -> mech.gas_constant * sum(u[i] * (ChemMechSim.cp_over_R(th, T) - 1)
                                             for (i, th) in gas)
end

function build_problem(model::InterfaceSystem, u0::AbstractDict, tspan;
                       temperature=nothing, params=Pair[], jac=false, jac_chunked=false,
                       jac_strategy=:none, param_vjp=false, abstol=1e-18, abstol_basis=:legacy,
                       negative_tolerance=something(abstol,1e-18))
    !jac && !jac_chunked && jac_strategy === :none && !param_vjp ||
        throw(ArgumentError("interfaces support only jac_strategy=:none without param_vjp"))
    sys = model.sys
    adiabatic = model.energy === :adiabatic
    if adiabatic
        (haskey(u0, "T") || haskey(u0, :T)) &&
            throw(ArgumentError("set the initial temperature only with temperature, not u0"))
        isnothing(temperature) && throw(ArgumentError("supply the initial temperature in K"))
        u0 = merge(u0, Dict("T" => _positive(temperature, u"K", "temperature")))
    end
    _check_initial(model, u0)
    ps = Dict(getname(p) => p for p in parameters(sys))
    inputs = Pair[ChemMechSim._u0_pairs(model, u0)...]
    for (p, value) in params
        name = p isa Symbol ? p : getname(p)
        if adiabatic
            name === :T && throw(ArgumentError("temperature is a state, not a parameter"))
            (name === :R_gas || occursin(r"^(Tmid_sp|sp-?\d+_a\d[lh]$)", String(name))) &&
                throw(ArgumentError("set $name in the mechanism before coupling an adiabatic system"))
        end
        haskey(ps, name) && !startswith(String(name), "ifc_") ||
            throw(ArgumentError("expected a gas parameter, got $name"))
        name === :R_gas && ChemMechSim._check_gas_constant(model.air.mech, value)
        if name === :T
            temperature === nothing || throw(ArgumentError("duplicate temperature"))
            temperature = value
        else
            push!(inputs, ps[name] => value)
        end
    end
    if !adiabatic && temperature !== nothing
        T = _positive(temperature, u"K", "temperature")
        haskey(ps, :T) && push!(inputs, ps[:T] => T)
    elseif haskey(ps, :T)
        throw(ArgumentError("supply temperature in K for this coupled system"))
    end
    tol = ChemMechSim.solver_abstol(model, negative_tolerance; basis=abstol_basis)
    pools = Tuple{Float64,Vector{Tuple{Int,Int}}}[]
    if model.site_balance === :eliminate
        for inst in model.instances
            inst.interface.surface === nothing && continue
            ads = [(state_index(model, inst.id, r), r.sites)
                   for r in inst.interface.refs if r isa Adsorbate]
            cap = _capacity(inst) * ChemMechSim.state_layout(model).reference_volume
            margin = sum(n * tol[i] for (i, n) in ads; init=0.0)
            push!(pools, (cap + max(margin, 8eps(cap)), ads))
        end
    end
    iT = adiabatic ? state_index(sys, "T") : nothing
    capacity = adiabatic ? _heat_capacity(model) : nothing
    function invalid(u, p, t)
        any(i -> !isfinite(u[i]) || u[i] < -tol[i], eachindex(u)) && return true
        if adiabatic
            u[iT] > 0 || return true
            cv = capacity(u, u[iT])
            isfinite(cv) && cv > 0 || return true
        end
        for (limit, ads) in pools
            occupied = sum(n * u[i] for (i, n) in ads; init=0.0)
            occupied > limit && return true
        end
        return false
    end
    options = ChemMechSim._tolerance_options(sys, abstol, abstol_basis)
    prob = ODEProblem(sys, inputs, tspan; isoutofdomain=invalid, options...)
    if adiabatic
        cv = capacity(prob.u0, prob.u0[iT])
        isfinite(cv) && cv > 0 ||
            throw(ArgumentError("initial gas heat capacity must be finite and positive"))
    end
    return prob
end

function simulate(model::InterfaceSystem, tspan=(0.0, 1.0); u0, solver=Tsit5(),
                  temperature=nothing, params=Pair[], jac=false, jac_chunked=false,
                  jac_strategy=:none, param_vjp=false, abstol=1e-18, abstol_basis=:legacy, kwargs...)
    prob = build_problem(model, u0, tspan; temperature, params, jac, jac_chunked,
                         jac_strategy, param_vjp, abstol, abstol_basis)
    return solve(prob, solver; kwargs...)
end
