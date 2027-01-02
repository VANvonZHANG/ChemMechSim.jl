using ModelingToolkit: @register_symbolic, @register_derivative
using DynamicQuantities: Quantity, ustrip

# MTK probes a single unit per opaque function, so keq contains only the
# dimensionless Gibbs factor. The reaction-specific concentration power stays symbolic.
const KEQ_TABLE = Dict{Int,Union{KcData{NASA7},KcData{ThermoModel}}}()
const KEQ_NEXT_ID  = Ref(0)

"Dimensionless Gibbs factor for the registered reaction."
keq(T, rxid::Int)    = exp(-_delta_g_over_RT_data(KEQ_TABLE[rxid], T))
keq(T::Real, rxid::Int)::promote_type(typeof(T), Float64) =
    exp(-_delta_g_over_RT_data(KEQ_TABLE[rxid], T))
"Numeric ∂/∂T of exp(-Δg°/RT) for the registered call node."
keq_dT(T, rxid::Int) = _keq_dimless_dT(KEQ_TABLE[rxid], T)
keq_dT(T::Real, rxid::Int)::promote_type(typeof(T), Float64) =
    _keq_dimless_dT(KEQ_TABLE[rxid], T)

# Data-layer Δg°/RT (sum of ν·g_over_RT) and its T-derivative. Used by the opaque keq node so
# the lowering layer does NOT re-invoke the symbolic Gibbs polynomials.
function _delta_g_over_RT_data(kcd::KcData, T)
    g = 0.0
    for (th, nu) in kcd.prod;  g += nu * g_over_RT(th, T); end
    for (th, nu) in kcd.react; g -= nu * g_over_RT(th, T); end
    return g
end
# Analytic ∂(exp(-Δg°/RT))/∂T via the Gibbs-Helmholtz relation ∂(g/RT)/∂T = -(h/RT)/T:
#   ∂(exp(-g/RT))/∂T = -exp(-g/RT) · ∂(g/RT)/∂T = exp(-g/RT) · (h/RT)/T.
function _keq_dimless_dT(kcd::KcData, T)
    g_RT = _delta_g_over_RT_data(kcd, T)
    h_RT = 0.0
    for (th, nu) in kcd.prod;  h_RT += nu * h_over_RT(th, T); end
    for (th, nu) in kcd.react; h_RT -= nu * h_over_RT(th, T); end
    return exp(-g_RT) * h_RT / T
end

# Quantity-dispatch: MTK's check_units walks the call node with Quantity args (incl. a unitless
# Quantity for the literal rxid). ustrip → Float64 method → result is dimensionless (no re-wrap
# needed for keq; keq_dT gets a 1/K unit). rxid may arrive as Int (numeric call) or unitless
# Quantity (unit check). The returned unit is INVARIANT across reactions (always dimensionless
# for keq, always 1/K for keq_dT) — required because MTK probes with id=Quantity(1.0) and
# applies the result to every call node.
_keq_id_int(id::Int)      = id
_keq_id_int(id::Real)     = Int(id)
_keq_id_int(id::Quantity) = Int(ustrip(id))
keq(T::Real, rxid::Real)    = keq(T, _keq_id_int(rxid))
keq_dT(T::Real, rxid::Real) = keq_dT(T, _keq_id_int(rxid))
keq(T::Quantity, rxid::Int)      = keq(ustrip(T), rxid)                  # dimensionless Quantity
keq(T::Quantity, rxid::Real)     = keq(ustrip(T), _keq_id_int(rxid))     # dimensionless Quantity
keq(T::Quantity, rxid::Quantity) = keq(ustrip(T), _keq_id_int(rxid))     # dimensionless Quantity
keq(T::Quantity, rxid)           = keq(ustrip(T), _keq_id_int(rxid))     # dimensionless Quantity
keq_dT(T::Quantity, rxid::Int)      = keq_dT(ustrip(T), rxid) / u"K"              # 1/K unit
keq_dT(T::Quantity, rxid::Real)     = keq_dT(ustrip(T), _keq_id_int(rxid)) / u"K" # 1/K unit
keq_dT(T::Quantity, rxid::Quantity) = keq_dT(ustrip(T), _keq_id_int(rxid)) / u"K" # 1/K unit
keq_dT(T::Quantity, rxid)           = keq_dT(ustrip(T), _keq_id_int(rxid)) / u"K" # 1/K unit

@register_symbolic keq(T, rxid::Int)
@register_symbolic keq_dT(T, rxid::Int)
@register_derivative keq(T, rxid) 1 keq_dT(T, rxid)     # ∂/∂T  (rxid literal Int — no rule)

# ThermoReverse net rate: forward minus reverse.

"Net rate = forward − reverse for a reversible reaction (direct path). ExplicitReverse uses the
 general forward dispatch (_direct_rate) since its reverse is independent of the forward k_f.
 ThermoReverse needs the forward k_f (for k_r = k_f/K_c); `symbolic_kf` provides the per-kinetics
 effective rate constant (elementary, ThirdBody, or Troe) so K_c-based reverse works for any
 forward kinetics type (an early elementary-only guard here previously blocked
 ThirdBody/Troe under ThermoReverse; removed when this was generalized)."
function _net_rate(rx::ReactionData, mech, cvar, T, j, ctx)
    policy = rx.reverse_policy
    if policy isa ExplicitReverse
        fwd = _direct_rate(rx.kinetics, rx, mech, cvar, T, j, ctx)
        return fwd - _reverse_rate(policy, rx, mech, cvar, T, j, ctx)
    end
    if policy isa EquilibriumReverse || (policy isa ThermoReverse && (mech isa _BulkDefinition || _has_bulk_thermo(mech)))
        _compatible_orders(rx) || throw(ArgumentError("reaction $j incompatible reverse orders"))
        kf = symbolic_kf(rx.kinetics, ctx)
        K = _symbolic_kc(mech,rx,ctx)
        return kf * _mass_action(rate_powers(rx),cvar) - (kf/K) * _mass_action(_reverse_powers(rx),cvar)
    end
    if policy isa ThermoReverse
        kf = symbolic_kf(rx.kinetics, ctx)
        fwd = kf * _mass_action(rate_powers(rx), cvar)
        return fwd - _reverse_rate(policy, rx, mech, cvar, T, kf, ctx)
    end
    error("_net_rate: unsupported policy $(typeof(policy))")
end

_reverse_rate(::Irreversible, rx, mech, cvar, T, kf, ctx) = 0.0

"Reverse rates are mass-action over the forward products (kr·∏[products]^ν), so a
 negative product coefficient — the ensemble/bookkeeping stoichiometry of the KPP/MCM
 dialect, e.g. NCAR MM's `A => B - 2.0 XAOO` — would silently turn that factor into a
 division by concentration. Reversible lowering of negative product stoichiometry fails
 loudly instead; such reactions must be irreversible (`=>` / `Irreversible()`)."
function _assert_nonneg_products_for_reverse(rx::ReactionData)
    any(<(0.0), values(rx.products)) &&
        error("reverse rate cannot be lowered with negative product stoichiometry " *
              "(reverse mass-action over products would divide by concentration); use an " *
              "irreversible reaction (`=>` / Irreversible()) for negative product " *
              "coefficients. Reaction: $(rx.reactants) => $(rx.products)")
end

function _reverse_rate(::ThermoReverse, rx, mech, cvar, T, kf, ctx)
    _assert_nonneg_products_for_reverse(rx)
    _compatible_orders(rx) ||
        error("ThermoReverse requires reverse orders to differ from forward orders by stoichiometry")
    T === nothing &&
        error("_reverse_rate(ThermoReverse): K_c(T) needs a T parameter, but none exists.")
    id = (KEQ_NEXT_ID[] += 1)
    KEQ_TABLE[id] = KcData(rx, mech)
    dnu = sum(values(rx.products)) - sum(values(rx.reactants))
    # K_c(T) = exp(-Δg°/RT) · (P°/(R·T))^Δν. The Gibbs factor exp(-Δg°/RT) is the OPAQUE
    # call node (the part that blows up at scale); the (P°/RT)^Δν factor is inlined symbolically
    # so the conc^Δν unit is derived by standard symbolic unit arithmetic (MTK's per-call-node
    # unit probe is invariant — see keq docstring above). For Δν=0 the factor is 1 (skipped).
    Kc = iszero(dnu) ? keq(T, id) : keq(T, id) * (ctx.P_std / (ctx.R * T))^dnu
    return (kf / Kc) * _mass_action(_reverse_powers(rx), cvar)
end

"Reverse rate for an ExplicitReverse policy: kr(T)·∏products, kr from the policy's own rate law.
 The reverse powers determine the units of the independent rate coefficient."
function _reverse_rate(policy::ExplicitReverse, rx::ReactionData, mech, cvar, T, j, ctx)
    _assert_nonneg_products_for_reverse(rx)
    powers = _reverse_powers(rx)
    order = sum(values(powers))
    if policy.rate isa BulkRate
        return _handler_rate(policy.rate, ctx, order, "_rev") * _mass_action(powers, cvar)
    end
    policy.rate isa ElementaryArrhenius ||
        error("_reverse_rate(ExplicitReverse): non-Arrhenius reverse rate ($(typeof(policy.rate))) " *
              "deferred; use ElementaryArrhenius.")
    kin = policy.rate
    b, Ea = kin.b, kin.Ea
    prefix = "k_$(j)_rev"                                   # _rev suffix avoids name clash
    A = rate_param(Symbol(prefix, "_A"), kin.A, _k_unit(order, b))
    kr = if iszero(b) && iszero(Ea)
        A                                                   # constant rate, no T dependence
    elseif iszero(Ea)
        A * T^b                                             # power-law k=A·T^b, no θ
    else
        θ = rate_param(Symbol(prefix, "_theta"), Ea / ctx.mech.gas_constant, u"K")
        _arrhenius_body(A, b, θ, T)                         # full: A·T^b·exp(-θ/T)
    end
    return kr * _mass_action(powers, cvar)
end

"LEGACY numeric inlined K_c(T) = exp(-Δg°/RT)·(P°/(R·T))^Δν.
 Kept as a numeric-test helper ONLY — _reverse_rate(ThermoReverse) now emits an opaque keq(T,id)
 call node and the data-layer `equilibrium_constant(KcData, T)` is the single source of truth.
 Tests in test/test_thermo.jl use this for the cross-check `equilibrium_constant ≈ _equilibrium_constant`.
 Δν = Σν_products − Σν_reactants. Δν=0 → factor is 1 (the existing behavior; current tests unaffected).
 Δg°/RT is dimensionless and (P°/RT)^Δν carries the concentration-basis unit — both pass the dim check."
function _equilibrium_constant(mech::Mechanism, rx::ReactionData, T, ctx)
    dnu = sum(values(rx.products)) - sum(values(rx.reactants))
    base = exp(-_delta_g_over_RT(mech, rx, T, ctx))
    iszero(dnu) && return base
    return base * (ctx.P_std / (ctx.R * T))^dnu
end

"LEGACY numeric ∂g°/RT for the legacy `_equilibrium_constant` (see its docstring).
 Kept for the legacy numeric-only K_c helper; the opaque keq call node does NOT use it."
function _delta_g_over_RT(mech::Mechanism, rx::ReactionData, T, ctx)
    g = 0.0
    for (sid, nu) in rx.products;  g += nu * _g_over_RT(_thermo_of(mech, sid), T, sid, ctx); end
    for (sid, nu) in rx.reactants; g -= nu * _g_over_RT(_thermo_of(mech, sid), T, sid, ctx); end
    return g
end

function _nasa7_coeffs(m::NASA7, T::Num)
    m.low_coeffs == m.high_coeffs && return m.low_coeffs
    return map((a, b) -> ifelse(T <= m.Tmid, a, b), m.low_coeffs, m.high_coeffs)
end

function _region(m, T::Num)
    coeffs = last(m.data)
    for i in length(m.data)-1:-1:1
        lower = m isa NASA9 ? T < m.ranges[i+1] : T <= m.ranges[i+1]
        coeffs = map((a, b) -> ifelse(lower, a, b), m.data[i], coeffs)
    end
    return coeffs
end

function _temperature_number(T::Num, sid, ctx)
    unit = get!(ctx.coeff_cache, sid) do
        rate_param(Symbol("Tref_sp", sid), 1.0, u"K")
    end
    return T/unit
end

_g_over_RT(m::ThermoModel, T::Real, sid, ctx) = g_over_RT(m, T)
_g_over_RT(m::ThermoModel, T::Num, sid, ctx) = g_over_RT(m, _temperature_number(T, sid, ctx))
_cp_over_R(m::ThermoModel, T::Num, sid, ctx) = cp_over_R(m, _temperature_number(T, sid, ctx))
_h_over_RT(m::ThermoModel, T::Num, sid, ctx) = h_over_RT(m, _temperature_number(T, sid, ctx))

function _g_over_RT(m::NASA7, T::Num, sid, ctx)
    coeffs, _, T_ref = _nasa7_coeffs_sym(m, T, sid, ctx)
    a1 = coeffs[1]
    return _nasa7_h(coeffs, T) - (_nasa7_s(coeffs, T) - a1*log(T) + a1*log(T / T_ref))
end

"Build NASA7's 7 unit-bearing symbolic coefficients for species `sid`, selected by
 `ifelse(T <= Tmid, lo, hi)`. a_i·T^(i-1) is dimensionless (i=1..5), a6∈K makes a6/T and a6
 dimensionless via the 1/T and (h/RT) terms, a1/a7 are dimensionless, Tmid∈K makes the range
 test unit-consistent, Tref=1 K makes log(T/Tref) dimensionless. Cached per sid within one
 lower_to_mtk call so cp/R, h/RT, g/RT share one coefficient set (no duplicate-name params).
 Returns ((a1..a7), Tmid_K, T_ref). Verified 2026-07-02."
function _nasa7_coeffs_sym(m::NASA7, T, sid, ctx)
    c = get(ctx.coeff_cache, sid, nothing)
    c === nothing || return c
    Tmid_K = rate_param(Symbol("Tmid_sp", sid), m.Tmid, u"K")
    T_ref  = rate_param(Symbol("Tref_sp", sid), 1.0, u"K")
    lo, hi = m.low_coeffs, m.high_coeffs
    a1 = ifelse(T <= Tmid_K, _sp(sid, :a1l, lo[1], u"1"),    _sp(sid, :a1h, hi[1], u"1"))
    a2 = ifelse(T <= Tmid_K, _sp(sid, :a2l, lo[2], u"K^-1"), _sp(sid, :a2h, hi[2], u"K^-1"))
    a3 = ifelse(T <= Tmid_K, _sp(sid, :a3l, lo[3], u"K^-2"), _sp(sid, :a3h, hi[3], u"K^-2"))
    a4 = ifelse(T <= Tmid_K, _sp(sid, :a4l, lo[4], u"K^-3"), _sp(sid, :a4h, hi[4], u"K^-3"))
    a5 = ifelse(T <= Tmid_K, _sp(sid, :a5l, lo[5], u"K^-4"), _sp(sid, :a5h, hi[5], u"K^-4"))
    a6 = ifelse(T <= Tmid_K, _sp(sid, :a6l, lo[6], u"K"),    _sp(sid, :a6h, hi[6], u"K"))
    a7 = ifelse(T <= Tmid_K, _sp(sid, :a7l, lo[7], u"1"),    _sp(sid, :a7h, hi[7], u"1"))
    c = ((a1, a2, a3, a4, a5, a6, a7), Tmid_K, T_ref)
    ctx.coeff_cache[sid] = c
    return c
end

"Symbolic dimensionless cp/R for a unit-bearing T (energy equation).
 Calls the data-layer _nasa7_cp body (single polynomial definition; T2 dedup)."
function _cp_over_R(m::NASA7, T::Num, sid, ctx)
    coeffs, _, _ = _nasa7_coeffs_sym(m, T, sid, ctx)
    return _nasa7_cp(coeffs, T)
end

"Symbolic dimensionless h/RT for a unit-bearing T (energy equation).
 Calls the data-layer _nasa7_h body (single polynomial definition; T2 dedup)."
function _h_over_RT(m::NASA7, T::Num, sid, ctx)
    coeffs, _, _ = _nasa7_coeffs_sym(m, T, sid, ctx)
    return _nasa7_h(coeffs, T)
end

"Species-keyed unit-bearing parameter for NASA7 coefficients (rate_param wrapper)."
_sp(sid, tag, val, unit) = rate_param(Symbol("sp", sid, "_", tag), val, unit)

_species_by_id(mech::Mechanism, sid::SpeciesID) = species_by_id(mech, sid)
function _thermo_of(mech::Mechanism, sid::SpeciesID)
    sp = _species_by_id(mech, sid)
    isnothing(sp.thermo) && error("missing thermo for species $(sp.name) (id $sid)")
    return sp.thermo
end
