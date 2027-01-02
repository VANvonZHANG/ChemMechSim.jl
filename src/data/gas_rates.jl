_numeric_k(k::ElementaryArrhenius, T, R, c) = _arrhenius_body(k.A,k.b,k.Ea/R,T)
_numeric_k(k::AbstractKinetics, T, R, c) = rate_constant(k,T;R)
_numeric_k(k::PlogRate, T, R, c) = plog_rate(k,T,R*T*sum(values(c));R)
_bath(k,c) = sum(get(k.efficiencies,i,1.)*x for (i,x) in c)
_numeric_k(k::ThirdBodyArrhenius, T, R, c) = _numeric_k(k.base,T,R,c)*_bath(k,c)

function _numeric_k(k::Union{TroeFalloff,LindemannFalloff}, T, R, c)
    high = _numeric_k(k.high_rate,T,R,c)
    lo = _numeric_k(k.low_rate,T,R,c)*_bath(k,c)
    iszero(lo) && return zero(lo)
    Pr = lo/high
    if k isa TroeFalloff
        tp = k.troe
        return lo/(1+Pr)*_troe_F_body(tp.α,tp.T1,tp.T2,tp.T3,Pr,T)
    end
    return lo/(1+Pr)
end

"Gas reaction progress in mol/(m³ s) for concentrations in gas declaration order."
function gas_rates(mech::Mechanism, C::AbstractVector, T::Real)
    isnothing(mech.gas_id) && throw(ArgumentError("gas_rates requires a gas phase"))
    length(C) == length(mech.species) || throw(ArgumentError("expected one concentration per gas species"))
    T > 0 && isfinite(T) || throw(ArgumentError("invalid gas temperature"))
    c = Dict(s.id=>v for (s,v) in zip(mech.species,C))
    custom = _has_bulk_thermo(mech)
    factor(side) = prod(c[id]^n for (id,n) in side; init=1.)
    R = mech.gas_constant
    map(enumerate(mech.reactions)) do (i,rx)
        kf = _numeric_k(rx.kinetics,T,R,c)
        policy = rx.reverse_policy
        Kc = if policy isa EquilibriumReverse || (custom && policy isa ThermoReverse)
            _compatible_orders(rx) || throw(ArgumentError("reaction $i incompatible reverse orders"))
            _check_equilibrium(mech,mech,rx,T,R*T*sum(C),"reaction $i")
        elseif policy isa ThermoReverse
            equilibrium_constant(KcData(rx,mech),T)
        else
            missing
        end
        kr = !ismissing(Kc) ? kf/Kc :
             policy isa ExplicitReverse ? _numeric_k(policy.rate,T,R,c) : 0.
        forward = kf * factor(rate_powers(rx))
        reverse = policy isa Irreversible ? 0. : kr * factor(_reverse_powers(rx))
        source = isempty(mech.gas_rows) ? nothing : mech.gas_rows[i]
        (; source,kf,kr,Kc,forward,reverse,net=forward-reverse)
    end
end
