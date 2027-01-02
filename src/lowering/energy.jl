"Check the denominator in the generated RHS even for solvers that ignore isoutofdomain."
function _checked_cv(T::Real, cv::Real)
    isfinite(T) && T > 0 || throw(DomainError(T, "gas temperature must be finite and positive"))
    isfinite(cv) && cv > 0 || throw(DomainError(cv, "gas heat capacity must be finite and positive"))
    return cv
end
_checked_cv(T::Quantity, cv::Quantity) = cv
@register_symbolic _checked_cv(T, cv)
@register_derivative _checked_cv(T, cv) 1 0
@register_derivative _checked_cv(T, cv) 2 1

"Use the gas amount balances before MTK reorders them. Only the gas stores energy."
function _temperature_rhs(mech, nvar, T, eqs, tcx, constP, coupled)
    offset = constP ? 0 : 1
    source = capacity = 0.0
    for (i, sp) in enumerate(mech.species)
        isnothing(sp.thermo) && error(":adiabatic requires thermo data for $(sp.name)")
        source += (_h_over_RT(sp.thermo, T, sp.id, tcx) - offset) * eqs[i].rhs
        capacity += (_cp_over_R(sp.thermo, T, sp.id, tcx) - offset) * nvar[sp.id] * tcx.R
    end
    return -tcx.R * T * source / (coupled ? _checked_cv(T, capacity) : capacity)
end
