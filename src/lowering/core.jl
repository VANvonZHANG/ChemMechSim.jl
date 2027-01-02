"net rate of change Σⱼ netstoichⱼᵢ·rateⱼ for the species with id `sid`."
function _species_rhs(sid::SpeciesID, mech, rates, interfaces=nothing)
    rhs = 0.0
    for (j, rx) in enumerate(mech.reactions)
        interfaces !== nothing && haskey(interfaces.replaced, j) && continue
        net = get(rx.products, sid, 0.0) - get(rx.reactants, sid, 0.0)
        iszero(net) || (rhs += net * rates[j])
    end
    return rhs
end

"True iff `config` is lowerable: concentration basis; energy ∈ {:isothermal,:adiabatic};
 constraint ∈ {:none,:constant_volume,:constant_pressure}; :adiabatic allows const-V or const-P,
 :isothermal allows any constraint; eos ∈ {:off,:ideal_gas}; :constant_pressure REQUIRES :ideal_gas
 (V is defined by the EOS). Const-P lowering stays a pure ODE (moles basis; V and c observed)."
_lowerable(c::MechanismConfig) =
    c.state_basis === :concentration &&
    c.energy in (:isothermal, :adiabatic) &&
    (c.energy === :adiabatic ? c.constraint in (:constant_volume, :constant_pressure)
                             : c.constraint in (:none, :constant_volume, :constant_pressure)) &&
    (c.constraint === :constant_pressure ? c.eos === :ideal_gas : c.eos in (:off, :ideal_gas))

"Lower a gas mechanism to a compiled MTK system with amount states in mol."
function lower_to_mtk(mech::Mechanism; config::MechanismConfig=MechanismConfig(),
                      checks::Bool=true, volume=nothing, reference_volume=nothing)
    _require_gas_selection(mech)
    return _lower_to_mtk(mech, config, checks, nothing; volume, reference_volume)
end

function _bulk_observations(mech, nvar, cvar, used, prefix=""; complete=true)
    t = ModelingToolkit.t
    obs = Equation[]
    function observe(name, rhs, unit)
        isempty(prefix) || (name = Symbol(prefix, name))
        while name in used
            name = Symbol("obs_", name)
        end
        push!(used, name)
        v = _attach_unit(only(@variables ($(name))(t)), unit)
        push!(obs, v ~ rhs)
        return v
    end
    for sp in mech.species
        observe(Symbol(sp.name), cvar[sp.id], ChemUnits.conc)
    end
    complete || return obs
    total = observe(:n_total, sum(values(nvar)), ChemUnits.mol)
    has_mass = all(s -> isfinite(s.molecular_weight) && s.molecular_weight > 0, mech.species)
    if has_mass
        weighted = observe(:mw_total, sum(nvar[s.id]*s.molecular_weight for s in mech.species),
                           ChemUnits.mol)
    end
    for sp in mech.species
        n = nvar[sp.id]
        observe(Symbol("X_", sp.name), n/total, u"1")
        has_mass && observe(Symbol("Y_", sp.name), n*sp.molecular_weight/weighted, u"1")
    end
    return obs
end

function _volume_progress(mech, reactions, cvar, V, P, tcx, config, meff_eqs;
                          interfaces=nothing, offset=0, def=mech)
    meff_cache = Dict{Vector{Float64},Any}()
    return [interfaces !== nothing && haskey(interfaces.replaced, j) ? nothing :
            V * lower_reaction(rx, def, cvar, tcx.T, config, offset+j,
                RateCtx(mech, cvar, tcx.T, offset+j, effective_order(rx), tcx.R, tcx.P_std,
                        tcx.coeff_cache, P, meff_eqs, meff_cache))
            for (j, rx) in enumerate(reactions)]
end

function _lower_to_mtk(mech, config, checks, interfaces; volume, reference_volume)
    _lowerable(config) || error("lower_to_mtk: config not supported: $config")
    geom = _geometry(config, volume, reference_volume)
    constP = isnothing(geom.volume)
    adiabatic = config.energy === :adiabatic
    eos = config.eos === :ideal_gas
    t, D = ModelingToolkit.t, ModelingToolkit.D
    reserved = Set(Symbol(s.name) for s in mech.species)
    nvar = Dict{SpeciesID,Num}()
    for sp in mech.species
        name = Symbol("n_", sp.name)
        while name in reserved
            name = Symbol("raw_", name)
        end
        push!(reserved, name)
        nvar[sp.id] = _attach_unit(only(@species ($(name))(t)), ChemUnits.mol)
    end
    length(nvar) == length(mech.species) && allunique(s.name for s in mech.species) ||
        throw(ArgumentError("gas species need unique ids and names"))
    need_T = eos || (interfaces === nothing ? _needs_T(mech) : Interfaces._needs_temperature(mech, interfaces))
    T = adiabatic ? _attach_unit(only(@variables T(t)), u"K") :
        need_T ? rate_param(:T, 300.0, u"K") : nothing
    tcx = make_thermo_ctx(T, mech)
    P = constP ? rate_param(:P, P_STD, ChemUnits.press) :
        eos ? _attach_unit(only(@variables P(t)), ChemUnits.press) : nothing
    interfaces === nothing && _needs_P(mech) && P === nothing &&
        error("lower_to_mtk: pressure-dependent reactions require eos=:ideal_gas")
    bindings = Pair[]
    V = if constP
        _attach_unit(only(@variables V(t)), ChemUnits.vol)
    else
        vg = _attach_unit(only(@parameters V_g), ChemUnits.vol)
        push!(bindings, vg => geom.volume)
        vg
    end
    cvar = Dict(id => n/V for (id,n) in nvar)
    meff_eqs = Any[]
    progress = _volume_progress(mech, mech.reactions, cvar, V, P, tcx, config, meff_eqs;
                                interfaces)
    eqs = Equation[D(nvar[s.id]) ~ _species_rhs(s.id, mech, progress, interfaces) for s in mech.species]
    locals = Dict{Tuple{Symbol,Interfaces.LocalRef},Num}()
    if !isnothing(interfaces)
        ref = _attach_unit(only(@parameters V_ref), ChemUnits.vol)
        push!(bindings, ref => geom.reference_volume)
        Interfaces._add_sources!(eqs, interfaces, mech, cvar, T, ref, locals)
    end
    if adiabatic
        dT = _temperature_rhs(mech, nvar, T, eqs, tcx, constP, !isnothing(interfaces))
        push!(eqs, D(T) ~ dT)
    end
    used = Set{Symbol}([:V, :V_g, :V_ref, :P, :T, :t, :R_gas, :P_std])
    union!(used, getname.(values(nvar)))
    union!(used, getname.(values(locals)))
    union!(used, (getname(e.lhs) for e in meff_eqs))
    obs = _bulk_observations(mech, nvar, cvar, used)
    if constP
        push!(eqs, V ~ sum(values(nvar))*tcx.R*T/P)
    elseif config.constraint === :constant_volume && eos
        dn = _sum_species_rhs(mech, progress)
        push!(eqs, D(P) ~ tcx.R*(T*dn + (adiabatic ? sum(values(nvar))*dT : 0.0))/V)
    elseif eos
        push!(_needs_P(mech) ? eqs : obs, P ~ sum(values(nvar))*tcx.R*T/V)
    end
    append!(eqs, meff_eqs)
    sys = _compile_amounts(eqs, obs, bindings, checks, eos, tcx; adiabatic)
    return _with_layout(sys, geom, mech, nvar, interfaces, locals)
end

function _compile_amounts(eqs, obs, bindings, checks, eos, tcx; adiabatic=false)
    t, T = ModelingToolkit.t, tcx.T
    raw = System(eqs, t; name=:raw, checks, observed=obs, bindings)
    if eos
        ps = ModelingToolkit.parameters(raw)
        names = Set(getname.(ps))
        extras = [p for p in (tcx.R,T) if !(getname(p) in names) && !(adiabatic && isequal(p,T))]
        if !isempty(extras)
            raw = System(eqs, t, ModelingToolkit.unknowns(raw), [ps;extras];
                         name=:raw, checks, observed=obs, bindings)
        end
    end
    return mtkcompile(raw; checks)
end

_sum_species_rhs(mech, progress) =
    sum((sum(values(rx.products)) - sum(values(rx.reactants))) * progress[j]
        for (j,rx) in enumerate(mech.reactions); init=0.0)
