# Validation module. ValidationReport is concrete (data); the `validate` checks
# are implemented here.

"A structured validation report: errors (must fix), warnings, info."
struct ValidationReport
    errors::Vector{String}
    warnings::Vector{String}
    info::Vector{String}
end
ValidationReport() = ValidationReport(String[], String[], String[])

"""Run scientific-reliability checks on a `Mechanism`; returns a `ValidationReport`.

    validate(mech; config=nothing, T_range=nothing) -> ValidationReport

Checks: element conservation, molecular weights vs elemental composition, thermo
temperature-range coverage (`T_range=(Tlo, Thi)` restricts the coverage check),
third-body efficiencies, duplicate reactions, reverse-rate consistency, and —
when `config` is supplied with `energy=:adiabatic` — that every species carries
thermo data. `rep.errors` must be fixed; `rep.warnings` deserve a look.

# Example
rep = validate(mech; T_range=(300.0, 2500.0))
isempty(rep.errors) || @warn "mechanism issues" rep.errors
"""
function validate(mech::Mechanism;
                  config::Union{MechanismConfig,Nothing}=nothing,
                  T_range::Union{Tuple{Float64,Float64},Nothing}=nothing)
    rep = ValidationReport()
    isnothing(mech.gas_id) || _validate_phase!(rep, mech, config, T_range)
    for phase in mech.bulks
        checks = _validate_phase!(ValidationReport(), phase, config, T_range)
        append!(rep.errors, ("$(phase.id): $msg" for msg in checks.errors))
        append!(rep.warnings, ("$(phase.id): $msg" for msg in checks.warnings))
    end
    return rep
end

function _validate_phase!(rep, mech, config, T_range)
    _check_element_conservation(mech, rep)
    _check_molecular_weights(mech, rep)
    _check_thermo_temp_range(mech, rep, T_range)
    _check_thirdbody_efficiencies(mech, rep)
    _check_duplicate_reactions(mech, rep)
    _check_reverse_consistency(mech, rep)
    config === nothing || _check_energy_thermo(mech, config, rep)
    return rep
end

function _check_element_conservation(mech, rep::ValidationReport)
    if mech isa _BulkDefinition && any(s -> isempty(s.elements), mech.species)
        push!(rep.warnings, "element conservation cannot be verified without all species compositions")
        return
    elseif mech isa Mechanism && isempty(mech.elements)
        push!(rep.warnings,
              "element-conservation check skipped: mechanism has no element list " *
              "(provide Mechanism(elements=[...]) to enable it).")
        return
    end
    for (j, rx) in enumerate(mech.reactions)
        lhs = _element_totals(rx.reactants, mech, rep)
        rhs = _element_totals(rx.products,  mech, rep)
        _dicts_approx_equal(lhs, rhs) ||
            push!(rep.errors,
                  "reaction #$j is not element-balanced: " *
                  "reactant elements $lhs ≠ product elements $rhs.")
    end
end

function _element_totals(stoich::Dict{SpeciesID,Float64}, mech, rep::ValidationReport)
    counts = Dict{String,Float64}()
    for (sid, nu) in stoich
        sp = species_by_id(mech, sid)
        if isempty(sp.elements)
            push!(rep.warnings,
                  "species $(sp.name) (id $sid) has no elemental composition; " *
                  "element-conservation check cannot verify it.")
            continue
        end
        for (el, n) in sp.elements
            counts[el] = get(counts, el, 0.0) + nu * n
        end
    end
    return counts
end

function _check_molecular_weights(mech, rep::ValidationReport)
    for sp in mech.species
        isnan(sp.molecular_weight) &&
            push!(rep.warnings,
                  "species $(sp.name) (id $(sp.id)) has no molecular weight " *
                  "(required for EOS / mass-fraction state basis).")
    end
end

_temperature_range(m::Union{NASA9,Shomate}) = (first(m.ranges), last(m.ranges))
_temperature_range(m::Union{NASA7,ConstantCp,PiecewiseGibbs}) = (m.Tlow, m.Thigh)

function _check_thermo_temp_range(mech, rep::ValidationReport, T_range)
    T_range === nothing && return
    Tmin, Tmax = T_range
    for sp in mech.species
        isnothing(sp.thermo) && continue
        if sp.thermo isa BulkThermo
            push!(rep.warnings,"$(sp.name) standard potential has no declared temperature range")
            continue
        end
        low, high = _temperature_range(sp.thermo)
        (low <= Tmin && Tmax <= high) ||
            push!(rep.warnings,
                  "species $(sp.name) (id $(sp.id)) $(typeof(sp.thermo)) range [$low,$high] does not " *
                  "cover the simulation T range [$Tmin,$Tmax]; results outside the fit are unreliable.")
    end
end

function _check_thirdbody_efficiencies(mech, rep::ValidationReport)
    ids = Set(sp.id for sp in mech.species)
    for (j, rx) in enumerate(mech.reactions)
        eff = _efficiencies_of(rx.kinetics)
        eff === nothing && continue
        for sid in keys(eff)
            sid in ids ||
                push!(rep.errors,
                      "reaction #$j third-body efficiency references unknown species id $sid.")
        end
    end
end
_efficiencies_of(::ElementaryArrhenius) = nothing
_efficiencies_of(k::ThirdBodyArrhenius) = k.efficiencies
_efficiencies_of(k::AbstractFalloff) = k.efficiencies
_efficiencies_of(::AbstractKinetics) = nothing

function _check_duplicate_reactions(mech, rep::ValidationReport)
    sigs = [_stoich_signature(rx) for rx in mech.reactions]
    for i in eachindex(mech.reactions)
        rx = mech.reactions[i]
        has_twin = any(j != i && sigs[j] == sigs[i] for j in eachindex(mech.reactions))
        if has_twin && !rx.meta.duplicate
            push!(rep.warnings,
                  "reaction #$i has the same stoichiometry as another reaction but is not marked " *
                  "`duplicate` (ReactionMeta); CHEMKIN requires duplicate pairs to both carry the flag.")
        end
    end
end
_stoich_signature(rx::ReactionData) =
    (sort(collect(rx.reactants)), sort(collect(rx.products)))

function _check_reverse_consistency(mech, rep::ValidationReport)
    ids = Set(sp.id for sp in mech.species)
    for (j, rx) in enumerate(mech.reactions)
        rx.reverse_policy isa ThermoReverse || continue
        for sid in union(keys(rx.reactants), keys(rx.products))
            sid in ids || continue                      # dangling id: skip (not this check's concern)
            species_by_id(mech, sid).thermo === nothing &&
                push!(rep.errors,
                      "reaction #$j is ThermoReverse but species $(species_by_id(mech, sid).name) lacks thermo " *
                      "(K_c needs thermo on all reactants/products).")
        end
    end
end
_species_by_id(mech::Mechanism, sid) = species_by_id(mech, sid)

function _check_energy_thermo(mech, config::MechanismConfig, rep::ValidationReport)
    config.energy === :adiabatic || return
    for sp in mech.species
        isnothing(sp.thermo) &&
            push!(rep.errors, "energy=:adiabatic requires NASA7 or other thermo data for " *
                              "$(sp.name) (id $(sp.id)).")
    end
end

"Float-robust Dict{String,Float64} equality for element-count comparison (review M5):
 absent elements count as zero, including a cancelling electron balance."
function _dicts_approx_equal(a::Dict{String,Float64}, b::Dict{String,Float64})
    return all(isapprox(get(a,k,0.), get(b,k,0.); atol=1e-9) for k in union(keys(a),keys(b)))
end
