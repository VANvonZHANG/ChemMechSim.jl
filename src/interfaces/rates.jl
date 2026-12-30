const COLLISION_R = 8.31446261815324  # J/(mol K), Cantera 3.2
_collision_factor(gas) = sqrt(COLLISION_R / (2π * _mass(gas)))

function _probability(x, label)
    x isa Real && isfinite(x) && 0 <= x <= 1 || throw(ArgumentError("$label must be in [0, 1]"))
    return Float64(x)
end

struct GasFilm
    speed::Float64
    GasFilm(speed) = new(_positive(speed, u"m/s", "GasFilm speed"))
end

struct LocalGamma
    value::Float64
    LocalGamma(x) = new(_probability(x, "LocalGamma"))
end

struct EffectiveGamma
    value::Float64
    EffectiveGamma(x) = new(_probability(x, "EffectiveGamma"))
end

struct Velocity
    value::Float64
    Velocity(x) = new(_nonnegative(x, u"m/s", "Velocity"))
end

abstract type InterfaceRate end

struct Uptake <: InterfaceRate
    gas::GasRef
    capture::Union{LocalGamma,EffectiveGamma,Velocity}
end

struct Sticking <: InterfaceRate
    gas::GasRef
    probability::Float64
    Sticking(gas::GasRef, probability) = new(gas, _probability(probability, "Sticking"))
end

struct Desorption <: InterfaceRate
    k::Float64
    Desorption(k) = new(_nonnegative(k, u"s^-1", "Desorption k"))
end

dependencies(law::Union{Sticking,Uptake}) = (law.gas,)
dependencies(::Desorption) = ()
rate_basis(::Union{Sticking,Uptake,Desorption}) = :area
needs_T(::InterfaceRate) = true
needs_T(law::Uptake) = !(law.capture isa Velocity)
needs_T(::Desorption) = false

struct RateView{C,T,A,S,F}
    concentrations::C
    temperature::T
    area::A
    site_density::S
    film_factor::F
    reactants::Dict{SpeciesRef,Float64}
    prefix::Union{Nothing,Symbol}
end

Base.getindex(view::RateView, ref::SpeciesRef) = view.concentrations[ref]
surface_density(view::RateView, ref::SurfaceRef) = view[ref] / view.area
coverage(view::RateView, ref::SurfaceRef) = _sites(ref) * surface_density(view, ref) / view.site_density

_parameter(::Nothing, field, value, unit) = value
_parameter(prefix::Symbol, field, value, unit) = rate_param(Symbol(prefix, "_", field), value, unit)
rate_parameter(view::RateView, field::Symbol, value, unit) =
    _parameter(view.prefix, field, canonical(value, unit), unit)

function _collision_speed(gas, T, prefix)
    factor = _parameter(prefix, :collision, _collision_factor(gas), u"m/s" / sqrt(u"K"))
    return factor * sqrt(T)
end

function _speed(law::Uptake, T, prefix)
    cap = law.capture
    cap isa Velocity && return _parameter(prefix, :velocity, cap.value, u"m/s")
    return cap.value * _collision_speed(law.gas, T, prefix)
end

function evaluate(law::Uptake, view)
    v = _speed(law, view.temperature, view.prefix) * view.film_factor
    return v * view[law.gas] / view.reactants[law.gas]
end

function evaluate(law::Sticking, view)
    v = law.probability * _collision_speed(law.gas, view.temperature, view.prefix)
    vacancy = only(ref for ref in keys(view.reactants) if ref isa Vacancy)
    return v * view[law.gas] * coverage(view, vacancy)^view.reactants[vacancy]
end

function evaluate(law::Desorption, view)
    k = rate_parameter(view, :desorption, law.k, u"s^-1")
    return k * surface_density(view, only(keys(view.reactants)))
end
