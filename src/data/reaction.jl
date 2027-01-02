# Reaction data types. Pure Julia (no MTK/unit dependency).
# Species referenced by SpeciesID integer keys, not nested objects.

# —— Reversibility policy (replaces reversible::Bool) ——

"""
    ReverseRatePolicy

Abstract supertype of the reversibility strategies: `Irreversible` (forward only),
`ExplicitReverse` (an explicit reverse rate law), `ThermoReverse` (reverse rate from
the thermodynamic equilibrium constant K_c(T)), or `EquilibriumReverse` (given K).
"""
abstract type ReverseRatePolicy end

"Reaction proceeds only forward."
struct Irreversible <: ReverseRatePolicy end

"Reaction has an explicit reverse rate law."
struct ExplicitReverse{R<:AbstractKinetics} <: ReverseRatePolicy
    rate::R
end

"Reverse rate derived from thermodynamic equilibrium constant K_c(T)."
struct ThermoReverse <: ReverseRatePolicy end

"""
    EquilibriumReverse(value; basis)

Use a positive constant or a function of temperature in K. Specify
`:concentration` for Kc in SI or `:activity` for dimensionless K°.
"""
struct EquilibriumReverse{K} <: ReverseRatePolicy
    value::K
    basis::Symbol
    function EquilibriumReverse(value; basis=nothing)
        basis in (:activity, :concentration) ||
            throw(ArgumentError("equilibrium basis must be :activity or :concentration"))
        new{typeof(value)}(value, basis)
    end
end

# —— Reaction metadata ——

"""
    ReactionMeta(; duplicate=false, orders=Dict(), reverse_orders=Dict())

Per-reaction bookkeeping: `duplicate` flags CHEMKIN-style duplicate reactions, and
`orders` holds non-mass-action reaction orders keyed by `SpeciesID` (empty = plain
mass action). `reverse_orders` overrides the powers on the reverse branch.
"""
struct ReactionMeta
    duplicate::Bool
    orders::Dict{SpeciesID,Float64}
    reverse_orders::Dict{SpeciesID,Float64}
end
ReactionMeta(duplicate, orders) = ReactionMeta(duplicate, orders, Dict{SpeciesID,Float64}())
ReactionMeta(; duplicate::Bool=false, orders=Dict(), reverse_orders=Dict()) =
    ReactionMeta(duplicate, orders, reverse_orders)

# —— Reaction data ——

"""
    ReactionData(; reactants, products, kinetics, reverse_policy=Irreversible(), meta=ReactionMeta())

One reaction. `reactants`/`products` are `Dict{SpeciesID,Float64}` stoichiometric
coefficient maps, `kinetics` the forward rate law (`AbstractKinetics`), `reverse_policy`
the reversibility strategy, and `meta` optional bookkeeping.

# Example
rxn = ReactionData(reactants=Dict(1 => 1.0), products=Dict(2 => 1.0),
                   kinetics=ElementaryArrhenius(0.5, 0.0, 0.0))   # k = 0.5 s⁻¹
"""
struct ReactionData
    reactants::Dict{SpeciesID,Float64}    # stoichiometric coefficients
    products::Dict{SpeciesID,Float64}
    kinetics::AbstractKinetics            # rate law (see kinetics.jl)
    reverse_policy::ReverseRatePolicy     # reversibility strategy
    meta::ReactionMeta

    function ReactionData(reactants, products, kinetics, policy, meta)
        policy isa Irreversible && !isempty(meta.reverse_orders) &&
            throw(ArgumentError("irreversible reaction cannot specify reverse orders"))
        new(reactants, products, kinetics, policy, meta)
    end
end

function ReactionData(; reactants::Dict{SpeciesID,Float64},
                        products::Dict{SpeciesID,Float64},
                        kinetics::AbstractKinetics,
                        reverse_policy::Union{Nothing,ReverseRatePolicy}=nothing,
                        reversible=nothing, reverse_rate=nothing, equilibrium_constant=nothing,
                        meta::ReactionMeta=ReactionMeta())
    count(!isnothing, (reverse_policy, reverse_rate, equilibrium_constant)) <= 1 ||
        throw(ArgumentError("choose only one reverse policy, reverse rate or equilibrium constant"))
    policy = if !isnothing(reverse_policy)
        reverse_policy
    elseif !isnothing(reverse_rate)
        ExplicitReverse(reverse_rate)
    elseif !isnothing(equilibrium_constant)
        equilibrium_constant isa EquilibriumReverse ||
            throw(ArgumentError("use EquilibriumReverse(value; basis) for the equilibrium constant"))
        equilibrium_constant
    else
        reversible === true ? ThermoReverse() : Irreversible()
    end
    isnothing(reversible) || reversible === !(policy isa Irreversible) ||
        throw(ArgumentError("reversible conflicts with the reverse strategy"))
    ReactionData(reactants, products, kinetics, policy, meta)
end

"Per-species rate-law powers: `meta.orders` overrides the stoichiometric coefficient
 per reactant, unlisted reactants keep ν. THE single source both the mass-action product
 and the effective total order consume — `load_mechanism` validates orders keys ⊆
 reactants; the belt-and-braces check below catches hand-built `ReactionData` that
 bypassed it. Returns `rx.reactants` itself when no override exists (zero-cost,
 bit-identical lowering for override-free mechanisms)."
function rate_powers(rx::ReactionData)
    orders = rx.meta.orders
    isempty(orders) && return rx.reactants
    powers = Dict{SpeciesID,Float64}()
    for (sid, ν) in rx.reactants
        powers[sid] = get(orders, sid, ν)
    end
    for sid in keys(orders)
        haskey(powers, sid) ||
            error("rate_powers: ReactionMeta.orders species $sid is not a reactant of the " *
                  "reaction — per-species orders must reference reactants (load_mechanism " *
                  "enforces this at parse time; hand-built ReactionData bypassed it).")
    end
    return powers
end

"Effective total reaction order = Σ per-species powers (`meta.orders` override, ν
 default). By construction N can never disagree with the mass-action powers — there is
 no way to state N directly (the scalar `kinetic-order` form was evaluated and rejected:
 P3 grilling, 2026-11-09)."
effective_order(rx::ReactionData) = sum(values(rate_powers(rx)))


"Reaction within a single phase, specified by local species IDs."
const BulkReaction = ReactionData

_reverse_powers(rx) = isempty(rx.meta.reverse_orders) ? rx.products : merge(rx.products, rx.meta.reverse_orders)
_delta_nu(rx) = sum(values(rx.products)) - sum(values(rx.reactants))

function _compatible_orders(rx)
    isempty(rx.meta.orders) && isempty(rx.meta.reverse_orders) && return true
    forward = merge(rx.reactants, rx.meta.orders)
    reverse = _reverse_powers(rx)
    return all(union(keys(forward), keys(reverse))) do id
        change = get(reverse,id,0.) - get(forward,id,0.)
        net = get(rx.products,id,0.) - get(rx.reactants,id,0.)
        isapprox(change, net; atol=1e-12, rtol=1e-12)
    end
end
