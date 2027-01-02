const _CONSISTENCY_LIMIT = 1e-12
const _CONSISTENCY_SCALE = 1.0u"mol/m^3"

function _equilibrium_comparison(expected, actual, log_residual)
    relative_error = abs(expm1(log_residual))
    return (; expected, actual, log_residual, relative_error, limit=_CONSISTENCY_LIMIT,
            passed=relative_error <= _CONSISTENCY_LIMIT)
end

function _equilibrium_cycles(def, constants)
    rows = Dict(sp.id => i for (i,sp) in enumerate(def.species))
    basis = Tuple{Int,Vector{Float64},SparseVector{Float64,Int}}[]
    cycles = NamedTuple[]
    for (j,K) in pairs(constants)
        isnothing(K) && continue
        rx = def.reactions[j]
        column = zeros(length(rows))
        for (sid, ν) in rx.products
            column[rows[sid]] += ν
        end
        for (sid, ν) in rx.reactants
            column[rows[sid]] -= ν
        end
        z = sparsevec([j], [1.], length(constants))
        scale = maximum(abs, column)
        for (pivot, v, weights) in basis
            factor = column[pivot]
            iszero(factor) && continue
            column .-= factor .* v
            column[pivot] = 0.
            z -= factor * weights
        end
        largest, pivot = findmax(abs, column)
        if largest > 64eps(Float64) * scale
            divisor = column[pivot]
            push!(basis, (pivot, column ./ divisor, z / divisor))
            continue
        end
        indices, weights = findnz(dropzeros!(z))
        directions = [i => w for (i,w) in zip(indices,weights)]
        log_expected = -sum((w * log(constants[i]) for (i,w) in directions if i != j); init=0.)
        comparison = _equilibrium_comparison(exp(log_expected), K, log(K) - log_expected)
        push!(cycles, (; reaction=j, directions, comparison...))
    end
    return cycles
end

function _consistency_rate(kin, T, P, R, concentrations, A=nothing)
    if kin isa ElementaryArrhenius
        rate = isnothing(A) ? kin : ElementaryArrhenius(A, kin.b, kin.Ea)
        return _numeric_k(rate, T, R, nothing)
    elseif kin isa BulkRate
        deps = kin.handler.dependencies
        :P in deps && isnothing(P) && return nothing
        isnothing(concentrations) && any(d -> d ∉ (:T,:P),deps) && return nothing
        return _evaluate_handler(kin.handler, T, P, concentrations)
    end
    return nothing
end

function _phase_consistency(m, def, id, T, mode; overrides=Dict(), reservoir=nothing, pressure=nothing,
                            concentrations=nothing)
    mode in (:off, :warn, :error) || throw(ArgumentError("consistency mode must be :off, :warn or :error"))
    constants = Union{Nothing,Float64}[nothing for _ in def.reactions]
    comparisons, skipped = NamedTuple[], NamedTuple[]
    for (j,rx) in enumerate(def.reactions)
        label = "$id reaction $j"
        policy = rx.reverse_policy
        Kc = _check_equilibrium(m, def, rx, T, pressure, label)
        open = !isnothing(reservoir) && (haskey(rx.reactants,reservoir) || haskey(rx.products,reservoir))
        if !isnothing(concentrations)
            for kin in (rx.kinetics,policy isa ExplicitReverse ? policy.rate : nothing)
                kin isa BulkRate || continue
                k = _evaluate_handler(kin.handler,T,pressure,concentrations)
                isfinite(k) && k >= 0 || throw(ArgumentError("$label invalid rate $k at $T K"))
            end
        end
        open && push!(skipped, (; reaction=j, reason=:open_reservoir))
        if policy isa Irreversible
            push!(skipped, (; reaction=j, reason=:irreversible))
            continue
        end
        if policy isa ExplicitReverse
            if !_compatible_orders(rx)
                push!(skipped, (; reaction=j, reason=:incompatible_orders))
                continue
            end
            kf = _consistency_rate(rx.kinetics, T, pressure, m.gas_constant, concentrations, get(overrides,(id,j),nothing))
            kr = _consistency_rate(policy.rate, T, pressure, m.gas_constant, concentrations)
            if isnothing(kf) || isnothing(kr)
                push!(skipped, (; reaction=j, reason=:state_dependent_rates))
                continue
            end
            all(k -> isfinite(k) && k >= 0, (kf,kr)) ||
                throw(ArgumentError("$label invalid rate coefficients $kf, $kr at $T K"))
            if iszero(kf) && iszero(kr)
                push!(skipped, (; reaction=j, reason=:disabled))
                continue
            end
            Kc = kf/kr
        end
        !isnothing(Kc) && isfinite(Kc) && Kc > 0 ||
            throw(ArgumentError("$label equilibrium constant must be finite and positive, got $Kc at $T K"))
        (mode === :off || open) && continue
        scale = canonical(_CONSISTENCY_SCALE, ChemUnits.conc)^_delta_nu(rx)
        constants[j] = Kc / scale
        policy isa ThermoReverse && continue
        standard = _thermo_kc(m, def, rx, T, pressure)
        if isnothing(standard)
            push!(skipped, (; reaction=j, reason=:missing_standard_state))
        else
            isfinite(standard) && standard > 0 ||
                throw(ArgumentError("$label invalid standard state equilibrium constant $standard at $T K"))
            comparison = _equilibrium_comparison(standard/scale, constants[j],
                                                 log(constants[j]) - log(standard/scale))
            push!(comparisons, (; reaction=j, comparison...))
        end
    end
    cycles = _equilibrium_cycles(def, constants)
    status = mode === :off ? :off : isempty(cycles) ? :no_cycle :
             any(isnothing, constants) ? :partial : :consistent
    for check in Iterators.flatten((comparisons, cycles))
        check.passed && continue
        status = :inconsistent
        source = haskey(check,:directions) ? "cycle $(check.directions)" : "standard state"
        conditions = isnothing(pressure) ? "$T K" : "$T K, $pressure Pa"
        msg = "$id reaction $(check.reaction) $source at $conditions, " *
              "expected $(check.expected), actual $(check.actual), log residual $(check.log_residual), " *
              "relative error $(check.relative_error) exceeds $(check.limit)"
        mode === :error && throw(ArgumentError(msg))
        @warn msg
    end
    return (; id, temperature=T, pressure, concentrations, concentration_scale=_CONSISTENCY_SCALE,
            status, constants, cycles, comparisons, skipped)
end

"""
    check_thermodynamic_consistency(mech; temperature=298.15, pressure=nothing, mode=:warn)

Check reversible reactions within each bulk phase at the given temperature (K)
and optional pressure (Pa). The result's `phases` dictionary uses phase IDs as keys.
Each entry lists independent `cycles`, standard-state `comparisons`, and `skipped`
checks with reasons. A positive weight in `directions` follows the reaction as
written. Ratios use dimensionless concentrations relative to 1 mol/m³.

`:no_cycle` means no cycle can be checked. When the checked cycles agree, `:partial`
indicates excluded reactions and `:consistent` indicates that every reaction was included.
`:error` throws on a mismatch. `:off` skips comparisons but still validates input.
"""
function check_thermodynamic_consistency(m::Mechanism; temperature=298.15, pressure=nothing, mode=:warn)
    T = Interfaces._positive(temperature, ChemUnits.temp, "temperature")
    P = isnothing(pressure) ? nothing : Interfaces._positive(pressure, ChemUnits.press, "pressure")
    reports = Dict{Symbol,NamedTuple}()
    definitions = isnothing(m.gas_id) ? m.bulks : (m, m.bulks...)
    for def in definitions
        id = def === m ? Symbol(m.gas_id) : def.id
        _check_bulk_network(m, def)
        reports[id] = _phase_consistency(m, def, id, T, mode; pressure=P)
    end
    return (; temperature=T, pressure=P, mode, phases=reports)
end
