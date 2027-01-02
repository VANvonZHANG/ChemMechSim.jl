# Layered API: extract_system / build_problem / simulate / generate_function.
# simulate/build_problem operate on a ChemPhaseSystem (a BatchReactor is one).
# generate_function returns standalone Julia code.
using SciMLBase: NoSpecialize, ODEFunction
using ModelingToolkit: generate_rhs

"""Extract the underlying ModelingToolkit `ODESystem` from a `ChemPhaseSystem`.

The returned system is `mtkcompile`d, so its states may be reordered relative to
the mechanism; inspect with `ModelingToolkit.unknowns` / `equations`. A
`BatchReactor` is accepted too (delegates to its wrapped phase).

# Example
sys = extract_system(reactor)   # then: ModelingToolkit.equations(sys)
"""
extract_system(phase::ChemPhaseSystem) = phase.sys

function _u0_pairs(phase, u0::AbstractDict)
    sys = extract_system(phase)
    layout = state_layout(sys)
    vars = ModelingToolkit.unknowns(sys)
    raw = Dict(String(k) => v for (k,v) in u0)
    length(raw) == length(u0) || throw(ArgumentError("duplicate initial conditions"))
    inputs = Pair[]
    for slot in layout.slots
        haskey(raw, slot.input) || throw(ArgumentError("missing initial value for $(slot.input)"))
        x = pop!(raw, slot.input)
        unit = isnothing(layout.volume) ? ChemUnits.mol : ChemUnits.conc
        n = canonical(x, unit) * _scale(layout, slot)
        isfinite(n) && n >= 0 || throw(ArgumentError("$(slot.input) requires a finite nonnegative initial value"))
        push!(inputs, slot.variable => n)
    end
    for (name,value) in raw
        name in ("T", "P") && isfinite(value) && value > 0 ||
            throw(ArgumentError("invalid initial $name"))
        i = findfirst(v -> String(getname(v)) == name, vars)
        isnothing(i) && throw(ArgumentError("$name is not a state"))
        push!(inputs, vars[i] => value)
    end
    return inputs
end

function _check_gas_constant(mech, value)
    canonical(value, u"J/(mol*K)") == mech.gas_constant ||
        throw(ArgumentError("R_gas conflicts with the mechanism gas constant. Set it on the mechanism."))
end

function _normalize_jac_strategy(jac::Bool, jac_chunked::Bool, jac_strategy::Symbol)
    # `jac_chunked` is kept as a deprecated no-op alias for `jac` (formerly selected the
    # shared-CSE Jacobian; that path was removed — see build_problem). It only contributes to
    # the "user wants a Jacobian" predicate below and no longer selects any specific strategy.
    jac_strategy === :shared_cse &&
        throw(ArgumentError(
            "jac_strategy=:shared_cse was removed (its Expr-surgery was fragile across " *
            "Symbolics versions). Use :auto (preferred — routes to :reaction_sharded when " *
            "supported) or :reaction_sharded / :none."))
    jac_strategy in (:auto, :reaction_sharded, :mtk, :none) ||
        throw(ArgumentError(
            "jac_strategy must be one of :auto, :reaction_sharded, :mtk, :none"))
    jac_strategy === :auto && return (jac || jac_chunked) ? :auto : :none
    jac_strategy === :mtk &&
        throw(ArgumentError("jac_strategy=:mtk is intentionally disabled for large mechanisms; use :reaction_sharded or :none"))
    return jac_strategy
end

"""Build an `ODEProblem` from a `ChemPhaseSystem` (a `BatchReactor` too).

    build_problem(phase, u0, tspan; params=Pair[], jac=false, jac_chunked=false,
                  jac_strategy=:auto, param_vjp=false, chunk_size=200,
                  cse_chunk_size=chunk_size, write_chunk_size=500)

`u0` is a `Dict(speciesname => value)` mapping species names to concentrations
[mol/m³], plus `"T"` for the initial temperature [K] in adiabatic modes; `params`
is an optional vector of `Pair(parameter => value)` (e.g. `[T => 500.0]`).
`jac=true` enables the analytic Jacobian: `jac_strategy` is `:auto` (default —
routes to `:reaction_sharded` when the mechanism and config support it, else
`:none` with a warning), `:reaction_sharded`, or `:none` (the solver ForwardDiff
Jacobian). `jac_chunked` is a deprecated alias of `jac`; the chunk-size kwargs
are retained for call-site compatibility. When P is a differential state
(const-V P-ODE) and `u0` omits `"P"`, P0 is auto-filled as
(Σ species c0)·R·T0 — the EOS initial pressure consistent with the supplied
composition/T. T0 comes from the temperature state in adiabatic mode,
or the T parameter (including overrides) in isothermal mode. At constant pressure
supply `n_A` in mol. An explicit initial volume must agree with the EOS.
Set the gas constant on the mechanism. Inconsistent `R_gas` overrides are rejected.

The problem carries the same converted absolute tolerance as `simulate`
(default 1e-6 for gas, 1e-18 with interfaces). An explicit `solve` keyword
overrides this value in raw solver units.

`param_vjp=true` (with `jac=true`'s `:reaction_sharded` path) attaches BOTH a state VJP
(computing dλ = Jᵀλ over the analytic Jacobian — required for routing) and a
parameter VJP (`vjp_p`, assembled from Sᵀλ + per-reaction local ForwardDiff), so the
adjoint skips SciMLSensitivity's AD tape entirely (no matrix, no tape). Not attachable
(energy/pressure-ODE modes, uncovered tunables, non-sharded jac path) degrades LOUDLY
to the default AD channel; do not pass an explicit `autojacvec` sensealg option — it
bypasses this channel. The T-parameter column of the gradient is zero by design in v1.
The attached closures share buffers per problem — solving the SAME problem from multiple
threads needs separately built problems.

# Example
prob = build_problem(reactor, u0, (0.0, 5e-3); jac=true)
"""
function build_problem(phase::ChemPhaseSystem, u0::AbstractDict, tspan;
                        params=Pair[], jac::Bool=false, jac_chunked::Bool=false,
                        jac_strategy::Symbol=:auto,
                        param_vjp::Bool=false,
                        chunk_size::Int=200, cse_chunk_size::Int=chunk_size,
                        write_chunk_size::Int=500, abstol=1e-6, abstol_basis=:legacy)
    sys = phase.sys
    options = _tolerance_options(sys, abstol, abstol_basis)
    layout = state_layout(sys)
    inputs = _u0_pairs(phase, u0)
    extras = @view inputs[(length(layout.slots)+1):end]
    T0, P0 = 300.0, nothing
    for (key,x) in Iterators.flatten((extras,params))
        name = key isa Symbol ? key : getname(key)
        if name === :T
            T0 = canonical(x, ChemUnits.temp)
            isfinite(T0) && T0 > 0 || throw(ArgumentError("invalid initial temperature"))
        elseif name === :R_gas
            _check_gas_constant(phase.mech, x)
        elseif name === :P
            P0 = canonical(x, ChemUnits.press)
            isfinite(P0) && P0 > 0 || throw(ArgumentError("invalid initial pressure"))
        end
    end
    if phase.config.energy === :adiabatic && !any(p -> getname(first(p)) == :T, extras)
        throw(ArgumentError("missing initial T"))
    end
    if phase.config.constraint === :constant_volume && phase.config.eos === :ideal_gas
        csum = sum(last(inputs[j]) for j in eachindex(layout.slots)) / layout.volume
        pressure = phase.mech.gas_constant * csum * T0
        isfinite(pressure) || throw(ArgumentError("nonfinite ideal-gas pressure"))
        if iszero(pressure) && (_needs_P(phase.mech) || phase.config.energy === :adiabatic)
            throw(ArgumentError("pressure-dependent or adiabatic kinetics require a nonempty gas"))
        end
        isnothing(P0) || isapprox(P0, pressure; rtol=1e-10) ||
            throw(ArgumentError("initial pressure conflicts with gas concentrations and temperature"))
        isnothing(P0) && push!(inputs, sys.P => pressure)
    elseif isnothing(layout.volume)
        total = sum(last(inputs[j]) for j in eachindex(layout.slots))
        isfinite(total) && total > 0 ||
            throw(ArgumentError("constant pressure requires positive total moles"))
        V0 = total * phase.mech.gas_constant * T0 / something(P0, P_STD)
        isnothing(layout.initial_volume) || isapprox(V0, layout.initial_volume; rtol=1e-10) ||
            throw(ArgumentError("initial volume conflicts with gas amounts, temperature and pressure"))
    end
    if !isnothing(phase.consistency)
        m = phase.mech
        id = Symbol(m.gas_id)
        values = Dict((k isa Symbol ? k : getname(k))=>x for (k,x) in params)
        overrides = Dict((id,j)=>values[Symbol("k_",j,"_A")] for j in eachindex(m.reactions)
                         if haskey(values,Symbol("k_",j,"_A")))
        P = isnothing(layout.volume) ? something(P0,P_STD) :
            m.gas_constant*T0*sum(last(inputs[j]) for j in eachindex(layout.slots))/layout.volume
        concentrations = if any(_has_bulk_rate,m.reactions)
            V = isnothing(layout.volume) ? V0 : layout.volume
            Dict(species(m,s.species).id => last(inputs[j])/V for (j,s) in enumerate(layout.slots))
        end
        _phase_consistency(m,m,id,T0,phase.consistency; overrides,pressure=P,concentrations)
    end
    pairs = [inputs; params]
    strategy = _normalize_jac_strategy(jac, jac_chunked, jac_strategy)
    # Resolve :auto: prefer :reaction_sharded (the only analytic path that scales to large
    # mechanisms) when the mechanism + config are fully supported; otherwise fall back to
    # :none (the ODE solver's default ForwardDiff). The shared-CSE path was removed (its
    # Expr-surgery broke across Symbolics versions); :auto no longer needs the cse_chunk_size
    # /write_chunk_size kwargs, but they remain in the signature for call-site compatibility.
    if strategy === :auto
        supported = _reaction_sharded_supports_mechconfig(phase.mech, phase.config)
        if !supported && (jac || jac_chunked)
            # An EXPLICIT analytic-Jacobian request must not degrade silently (the
            # 2026-09-20 lesson): name the blocking kinetics types and the outcome.
            bad = unique(typeof(rx.kinetics) for rx in phase.mech.reactions
                         if !_reaction_sharded_supports(rx))
            @warn "build_problem: jac=true requested, but the reaction-sharded Jacobian does " *
                  "not support these kinetics types: $(join(bad, ", ")) — falling back to " *
                  ":none (the solver's ForwardDiff). Pass jac_strategy=:none to request the " *
                  "fallback explicitly."
        end
        strategy = supported ? :reaction_sharded : :none
    end
    # param_vjp only lives on the :reaction_sharded path — an explicit request that cannot
    # be honored must not degrade silently (same lesson as the jac=true fallback above).
    if param_vjp && strategy !== :reaction_sharded
        @warn "build_problem: param_vjp=true ignored — the jac path is :$(strategy) " *
              "(param_vjp requires :reaction_sharded). Adjoint ∂f/∂p uses the default AD channel."
    end
    if strategy === :reaction_sharded
        prob_baseline = ODEProblem(sys, pairs, tspan)
        rhs_iip = generate_rhs(sys; expression=Val{false}, wrap_gfw=Val{false})[2]
        jac!, J_proto = build_reaction_sharded_jac(
            phase.mech; config=phase.config, checks=false, sys=sys)
        vjpp = nothing
        if param_vjp
            vjpp, gaps = build_param_vjp(phase.mech; config=phase.config,
                                         checks=false,  # phase already validated at construction
                                         sys=sys)
            vjpp === nothing && @warn(
                "build_problem: param_vjp=true not attachable — $(join(gaps, "; ")). " *
                "Adjoint ∂f/∂p falls back to the default AD channel (ReverseDiff tape).")
        end
        ofn = vjpp === nothing ?
            ODEFunction{true, NoSpecialize}(rhs_iip; sys, observed=prob_baseline.f.observed, jac=jac!, jac_prototype=J_proto) :
            ODEFunction{true, NoSpecialize}(rhs_iip; sys, observed=prob_baseline.f.observed, jac=jac!, jac_prototype=J_proto,
                                            vjp=_jac_vjp!(jac!, J_proto), vjp_p=vjpp)
        return ODEProblem(ofn, prob_baseline.u0, tspan, prob_baseline.p; options...)
    else
        return ODEProblem(sys, pairs, tspan; options...)
    end
end

"""The flat parameter vector of a built problem, in `parameters(sys)` order.

`prob.p` is an `MTKParameters` wrapper whose FIRST field is exactly this continuous
buffer, so `flat_params(prob)[j]` is the value of `parameters(sys)[j]` (defaults with
`build_problem(...; params=[...])` overrides baked in). The verified adjoint gradient
channel composes it with [`flat_to_mtk`](@ref):

    G(v) = solve(remake(prob, p = flat_to_mtk(prob, v)), alg;
                 saveat=[tf], sensealg=InterpolatingAdjoint()).u[end][i]
    Zygote.gradient(G, flat_params(prob))

NOTE (probe 2026-10-09): `remake(prob, p = v::Vector)` itself is broken on this
ModelingToolkit version (`FieldError: initials`, even outside AD), and feeding a raw
Vector to the generated RHS is *silently wrong* — always go through `flat_to_mtk`."""
function flat_params(prob)
    v = prob.p[1]                       # MTKParameters.getindex[1] = continuous buffer
    v isa AbstractVector || error("flat_params: prob.p[1] is not a vector — unexpected p shape")
    return copy(v)
end

"""Rebuild `prob.p`'s type with `v` as the continuous buffer (fields 2–6 shared).

`v` must be in `parameters(sys)` order — i.e. a mutated copy of
[`flat_params(prob)`](@ref). Uses the default struct constructor on the captured
template; `MTKParameters` only defines `getindex[1]/[2]`, so the remaining fields are
read with `getfield` (verified 2026-10-09, probe round 3)."""
function flat_to_mtk(prob, v::AbstractVector)
    p = prob.p
    n = length(p[1])
    length(v) == n ||
        throw(DimensionMismatch("flat_to_mtk: expected $n values (parameters(sys) order), got $(length(v))"))
    return typeof(p)(v, getfield(p, 2), getfield(p, 3),
                    getfield(p, 4), getfield(p, 5), getfield(p, 6))
end

"""
    state_index(sys, name; phase=nothing, instance=nothing)

Return the actual solver row for a physical species or a raw state name.
Use `instance` to distinguish repeated installations. Dynamic species use mol.
For a local interface species use `state_index(model, id, ref)`.
"""
function state_index(x, name::Union{Symbol,AbstractString}; phase=nothing, instance=nothing)
    sys = x isa ModelingToolkit.AbstractSystem ? x : extract_system(x)
    layout = state_layout(sys)
    key = String(name)
    if !isnothing(phase) || !isnothing(instance) ||
       (!isempty(layout.bulk_volumes) && any(s -> s.species == key, layout.slots))
        slot = _select(layout, key; phase, instance)
        slot.index > 0 || throw(ArgumentError("$name has no solver row"))
        return slot.index
    end
    slot = get(layout.gas, key, nothing)
    isnothing(slot) || return slot.index
    idx = findfirst(u -> String(getname(u)) == key, ModelingToolkit.unknowns(sys))
    isnothing(idx) && throw(KeyError(name))
    return idx
end

"""Simulate over `tspan` — one-call convenience over `build_problem` + `solve`.

    simulate(x, tspan=(0.0, 1.0); u0, solver=Tsit5(), params=Pair[], jac=false,
             jac_chunked=false, jac_strategy=:auto, param_vjp=false, chunk_size=200,
             cse_chunk_size=chunk_size, write_chunk_size=500, kwargs...)

`x` is a `ChemPhaseSystem` or a `BatchReactor`. `u0` maps species names to
concentrations [mol/m³] and `"T"` to the initial temperature [K]; `params` sets
parameter values (e.g. `[T => 500.0]`); `kwargs` forward to `solve` (`reltol`,
`abstol`, callbacks, ...). The default solver `Tsit5()` suits non-stiff toy
mechanisms; pass a stiff solver for real chemistry (e.g. `Rodas5P()` or
`FBDF()`). Jacobian options are those of `build_problem` (`jac=true` and
friends, incl. `param_vjp=true` for the tape-free adjoint ∂f/∂p channel — see
`build_problem` for its loud-fallback caveats).

# Example
reactor = BatchReactor(mech; mode=:adiabatic_constV)
sol = simulate(reactor, (0.0, 5e-3); u0=u0, solver=FBDF(), reltol=1e-8, abstol=1e-12)
"""
function simulate(phase::ChemPhaseSystem, tspan=(0.0, 1.0); u0, solver=Tsit5(),
                  params=Pair[], jac::Bool=false, jac_chunked::Bool=false,
                  jac_strategy::Symbol=:auto,
                  param_vjp::Bool=false,
                  chunk_size::Int=200, cse_chunk_size::Int=chunk_size,
                  write_chunk_size::Int=500, abstol=1e-6, abstol_basis=:legacy, kwargs...)
    prob = build_problem(phase, u0, tspan; params=params, jac=jac,
                         jac_chunked=jac_chunked, jac_strategy=jac_strategy,
                         param_vjp=param_vjp,
                         chunk_size=chunk_size, cse_chunk_size=cse_chunk_size,
                         write_chunk_size=write_chunk_size, abstol, abstol_basis)
    return solve(prob, solver; kwargs...)
end

"""Generate standalone RHS Julia code (an out-of-place function `Expr`) from an
MTK system — or from a `BatchReactor`/`ChemPhaseSystem` via its system."""
function generate_function(sys)
    rhss = [eq.rhs for eq in ModelingToolkit.full_equations(sys)]
    return first(ModelingToolkit.build_function(rhss, ModelingToolkit.unknowns(sys),
                                                ModelingToolkit.parameters(sys),
                                                [ModelingToolkit.t_nounits]))
end

# —— BatchReactor dispatch: delegate to the wrapped ChemPhaseSystem ——

"Extract the underlying MTK ODESystem from a BatchReactor."
extract_system(r::BatchReactor) = extract_system(r.phase)

"Build an ODEProblem from a BatchReactor. `u0` is a Dict(speciesname => value);
 `params` is an optional Pair vector."
build_problem(r::BatchReactor{ChemPhaseSystem}, u0::AbstractDict, tspan; kwargs...) =
    build_problem(r.phase, u0, tspan; kwargs...)

function simulate(r::BatchReactor{ChemPhaseSystem}, tspan=(0.0, 1.0); u0=nothing,
                  temperature=nothing, pressure=nothing, X=nothing, Y=nothing,
                  concentrations=nothing, amounts=nothing, mole_fractions=nothing,
                  mass_fractions=nothing, coverages=Dict(), params=Pair[], kwargs...)
    isempty(coverages) || throw(ArgumentError("coverages require installed surfaces"))
    if isnothing(u0) || u0 isa _BatchState || any(!isnothing, (temperature,pressure,X,Y,concentrations,amounts,mole_fractions,mass_fractions))
        u0, params = _gas_inputs(r; u0, temperature, pressure, X, Y, concentrations, amounts, mole_fractions, mass_fractions, params)
    end
    return simulate(r.phase, tspan; u0, params, kwargs...)
end

"Generate standalone RHS Julia code from a BatchReactor's system."
generate_function(r::BatchReactor) = generate_function(extract_system(r))

"Generate standalone Jacobian code from a BatchReactor's system."
generate_jacobian(r::BatchReactor; kwargs...) = generate_jacobian(extract_system(r); kwargs...)

"Generate standalone Jacobian Julia code from an MTK system (mirror of generate_function).
 `sparse=true` emits SparseMatrixCSC codegen (for large mechanisms). Accepts a
 `BatchReactor` via its system."
function generate_jacobian(sys; sparse::Bool=false)
    jac = ModelingToolkit.calculate_jacobian(sys; sparse=sparse)
    return _jacobian_code(sys, jac)
end

function _jacobian_code(sys, jac)
    # Export only the out-of-place function and share repeated rate and energy terms.
    return first(ModelingToolkit.build_function(jac,
                ModelingToolkit.unknowns(sys), ModelingToolkit.parameters(sys),
                [ModelingToolkit.t_nounits]; cse=true, iip_config=(true, false)))
end
