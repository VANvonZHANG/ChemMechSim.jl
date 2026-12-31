"NASA nine-coefficient polynomials in ascending temperature order."
struct NASA9 <: ThermoModel
    ranges::Vector{Float64}
    data::Vector{NTuple{9,Float64}}
end

"Shomate coefficients for T/1000, with cp and s in J/(mol K) and h in kJ/mol."
struct Shomate <: ThermoModel
    ranges::Vector{Float64}
    data::Vector{NTuple{7,Float64}}
    R::Float64
end

"Constant heat capacity with a reference enthalpy and entropy in molar SI units."
struct ConstantCp <: ThermoModel
    T0::Float64
    h0::Float64
    s0::Float64
    cp0::Float64
    Tlow::Float64
    Thigh::Float64
    R::Float64
end

"Tabulated Gibbs energies interpolated by continuous h and s with constant cp per interval."
struct PiecewiseGibbs <: ThermoModel
    ranges::Vector{Float64}
    data::Vector{NTuple{4,Float64}}
    Tlow::Float64
    Thigh::Float64
    R::Float64
end

_thermo_R(::ThermoModel) = R_GAS
_thermo_R(m::Union{Shomate,ConstantCp,PiecewiseGibbs}) = m.R

# NASA9 selects the upper interval at a boundary. Shomate and Gibbs use the lower one.
function _region(m, T)
    i = m isa NASA9 ? searchsortedlast(m.ranges, T) : searchsortedfirst(m.ranges, T) - 1
    return m.data[clamp(i, 1, length(m.data))]
end

function cp_over_R(m::NASA9, T::Real)
    a, b, c, d, e, f, g, _, _ = _region(m, T)
    return a/T^2 + b/T + c + d*T + e*T^2 + f*T^3 + g*T^4
end

function h_over_RT(m::NASA9, T::Real)
    a, b, c, d, e, f, g, h, _ = _region(m, T)
    return -a/T^2 + b*log(T)/T + c + d*T/2 + e*T^2/3 + f*T^3/4 + g*T^4/5 + h/T
end

function s_over_R(m::NASA9, T::Real)
    a, b, c, d, e, f, g, _, i = _region(m, T)
    return -a/(2T^2) - b/T + c*log(T) + d*T + e*T^2/2 + f*T^3/3 + g*T^4/4 + i
end

function cp_over_R(m::Shomate, T::Real)
    a, b, c, d, e, _, _ = _region(m, T)
    t = T/1000
    return (a + b*t + c*t^2 + d*t^3 + e/t^2) / m.R
end

function h_over_RT(m::Shomate, T::Real)
    a, b, c, d, e, f, _ = _region(m, T)
    t = T/1000
    return (a*t + b*t^2/2 + c*t^3/3 + d*t^4/4 - e/t + f) / (m.R*t)
end

function s_over_R(m::Shomate, T::Real)
    a, b, c, d, e, _, g = _region(m, T)
    t = T/1000
    return (a*log(t) + b*t + c*t^2/2 + d*t^3/3 - e/(2t^2) + g) / m.R
end

_cp_reference(m::ConstantCp, T) = (m.T0, m.h0, m.s0, m.cp0)
_cp_reference(m::PiecewiseGibbs, T) = _region(m, T)
cp_over_R(m::Union{ConstantCp,PiecewiseGibbs}, T::Real) = _cp_reference(m,T)[4] / m.R

function h_over_RT(m::Union{ConstantCp,PiecewiseGibbs}, T::Real)
    T0, h0, _, cp0 = _cp_reference(m, T)
    return (h0 + cp0*(T - T0)) / (m.R*T)
end

function s_over_R(m::Union{ConstantCp,PiecewiseGibbs}, T::Real)
    T0, _, s0, cp0 = _cp_reference(m, T)
    return (s0 + cp0*log(T/T0)) / m.R
end

function PiecewiseGibbs(nodes, gibbs, h0, Tlow, Thigh, R)
    anchor = findfirst(==(298.15), nodes)
    isnothing(anchor) && throw(ArgumentError("piecewise-Gibbs data requires a 298.15 K node"))
    segments = Vector{NTuple{4,Float64}}(undef, length(nodes)-1)
    # Propagate h and s in both directions from the single known enthalpy.
    for step in (-1, 1)
        h, s = h0, (h0 - gibbs[anchor])/nodes[anchor]
        for i in anchor:step:(step == 1 ? length(nodes)-1 : 2)
            j = i + step
            dT = nodes[j] - nodes[i]
            logratio = log(nodes[j]/nodes[i])
            cp = (gibbs[j] - gibbs[i] + dT*s) / (dT - nodes[j]*logratio)
            isfinite(cp) || throw(ArgumentError("invalid piecewise-Gibbs interval at $(nodes[i]) K"))
            segments[min(i,j)] = (nodes[i], h, s, cp)
            h += cp*dT
            s += cp*logratio
        end
    end
    return PiecewiseGibbs(nodes, segments, Tlow, Thigh, R)
end

function _dcp_over_R_dT(m::NASA7, T)
    a = _nasa7_coeffs(m, T)
    return a[2] + 2*a[3]*T + 3*a[4]*T^2 + 4*a[5]*T^3
end

function _dcp_over_R_dT(m::NASA9, T)
    a, b, _, d, e, f, g, _, _ = _region(m, T)
    return -2a/T^3 - b/T^2 + d + 2e*T + 3f*T^2 + 4g*T^3
end

function _dcp_over_R_dT(m::Shomate, T)
    _, b, c, d, e, _, _ = _region(m, T)
    t = T/1000
    return (b + 2c*t + 3d*t^2 - 2e/t^3) / (1000*m.R)
end

_dcp_over_R_dT(::Union{ConstantCp,PiecewiseGibbs}, T) = zero(T)
