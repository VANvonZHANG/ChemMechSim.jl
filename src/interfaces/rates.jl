const COLLISION_R = ChemMechSim.R_SI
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

"An incident gas colliding with an occupied site."
struct DirectHit <: InterfaceRate
    gas::GasRef
    target::Adsorbate
    probability::Float64
    DirectHit(gas::GasRef, target::Adsorbate, q) = new(gas, target, _probability(q, "DirectHit"))
end

struct AreaFlux <: InterfaceRate
    j::Float64
    AreaFlux(j) = new(_nonnegative(j, u"mol/m^2/s", "AreaFlux j"))
end

struct VolumeRate <: InterfaceRate
    R::Float64
    VolumeRate(R) = new(_nonnegative(R, u"mol/m^3/s", "VolumeRate R"))
end

dependencies(law::Union{Sticking,Uptake}) = (law.gas,)
dependencies(law::DirectHit) = (law.gas, law.target)
dependencies(::Union{AreaFlux,VolumeRate,Desorption}) = ()
rate_basis(::Union{Sticking,Uptake,Desorption,DirectHit,AreaFlux}) = :area
rate_basis(::VolumeRate) = :volume
needs_T(::InterfaceRate) = true
needs_T(law::Uptake) = !(law.capture isa Velocity)
needs_T(::Union{Desorption,AreaFlux,VolumeRate}) = false

struct RateView{C,T,A,S,F,P,G}
    concentrations::C
    temperature::T
    area::A
    site_density::S
    film_factor::F
    reactants::Dict{SpeciesRef,Float64}
    orders::Dict{SpeciesRef,Float64}
    prefix::P
    radius::G
    number_density::G
end

RateView(c, T, a, s, f, reactants, orders, prefix) =
    RateView(c, T, a, s, f, reactants, orders, prefix, nothing, nothing)

Base.getindex(view::RateView, ref::SpeciesRef) = view.concentrations[ref]
surface_density(view::RateView, ref::SurfaceRef) = view[ref] / view.area
coverage(view::RateView, ref::SurfaceRef) = _sites(ref) * surface_density(view, ref) / view.site_density

_parameter(::Nothing, field, value, unit) = value
_parameter(prefix::Symbol, field, value, unit) = rate_param(Symbol(prefix, "_", field), value, unit)
_parameter(binding::Pair, field, value, unit) =
    get(last(binding), Symbol(first(binding), "_", field), value)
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

function evaluate(law::Union{Sticking,DirectHit}, view)
    v = law.probability * _collision_speed(law.gas, view.temperature, view.prefix)
    target = _target(law, view.reactants)
    return v * view[law.gas] * coverage(view, target)^view.orders[target]
end

_target(::Sticking, reactants) = only(ref for ref in keys(reactants) if ref isa Vacancy)
_target(law::DirectHit, _) = law.target

evaluate(law::AreaFlux, view) = rate_parameter(view, :flux, law.j, u"mol/m^2/s")
evaluate(law::VolumeRate, view) = rate_parameter(view, :rate, law.R, u"mol/m^3/s")

_coefficient(law::Desorption, view) = rate_parameter(view, :desorption, law.k, u"s^-1")
evaluate(law::Desorption, view) =
    _coefficient(law, view) * surface_density(view, only(keys(view.reactants)))
