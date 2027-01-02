function _nonnegative(value, unit, label)
    x = try
        Float64(canonical(value, unit))
    catch err
        err isa Union{ErrorException,MethodError,InexactError} || rethrow()
        throw(ArgumentError("$label expects a number in $unit, got $value"))
    end
    isfinite(x) && x >= 0 || throw(ArgumentError("$label must be finite and nonnegative"))
    return x
end

function _positive(value, unit, label)
    x = _nonnegative(value, unit, label)
    x > 0 || throw(ArgumentError("$label must be positive"))
    return x
end

"A named reference to the original gas mechanism."
struct GasPhase <: ChemMechSim.AbstractBulkPhase
    id::Symbol
    mech::Mechanism
    function GasPhase(id, mech::Mechanism)
        isnothing(mech.gas_id) && throw(ArgumentError("cannot create gas $id without a gas definition"))
        new(id, mech)
    end
end

"An ideal site pool with a fixed site density in mol/m²."
struct SurfacePhase <: ChemMechSim.AbstractInterfacePhase
    id::Symbol
    site_density::Float64
    definition::Union{Nothing,ChemMechSim.SurfaceDefinition}
    SurfacePhase(id::Symbol; site_density, definition=nothing) =
        new(id, _positive(site_density, u"mol/m^2", "$id site_density"), definition)
end

abstract type SpeciesRef end

struct Gas <: SpeciesRef
    phase::GasPhase
    species::SpeciesData
    charge::Int

    function Gas(phase::GasPhase, name::Union{Symbol,AbstractString}; charge::Integer=0)
        key = String(name)
        matches = filter(sp -> sp.name == key, phase.mech.species)
        length(matches) == 1 ||
            throw(ArgumentError("expected one species $name in gas phase $(phase.id)"))
        new(phase, only(matches), charge)
    end
end

"A fixed gas concentration in mol/m³. Exchange with the bath does not change the gas state."
struct Bath <: SpeciesRef
    id::Symbol
    gas::Gas
    concentration::Float64
    Bath(id::Symbol; composition_of::Gas, concentration) =
        new(id, composition_of, _nonnegative(concentration, ChemUnits.conc, "$id concentration"))
end

_has_vacancy(p::SurfacePhase) = isnothing(p.definition) || !isnothing(p.definition.vacancy)

struct Vacancy <: SpeciesRef
    phase::SurfacePhase
    function Vacancy(phase::SurfacePhase)
        _has_vacancy(phase) ||
            throw(ArgumentError("$(phase.id) has no identified vacancy. Specify vacancies in load_mechanism"))
        new(phase)
    end
end

function _vacancy_species(v::Vacancy)
    def = v.phase.definition
    return isnothing(def) ? nothing : def.species[def.vacancy]
end

struct Composition
    atoms::Tuple{Vararg{Pair{String,Int}}}
    charge::Int

    function Composition(id; composition_of=nothing, elements=nothing, charge=nothing)
        if composition_of !== nothing
            composition_of isa SpeciesRef && elements === nothing && charge === nothing ||
                throw(ArgumentError("$id requires either composition_of or elements and charge"))
            elements = _elements(composition_of)
            charge = _charge(composition_of)
        end
        elements isa AbstractDict ||
            throw(ArgumentError("$id requires composition_of or an elements dictionary"))
        charge = something(charge, 0)
        charge isa Integer || throw(ArgumentError("$id charge must be an integer"))
        all(n isa Integer && (n > 0 || (String(atom) == "E" && n < 0)) for (atom,n) in elements) ||
            throw(ArgumentError("$id element counts must be positive integers"))
        atoms = sort!([String(k) => Int(n) for (k, n) in elements]; by=first)
        allunique(first, atoms) || throw(ArgumentError("$id has duplicate element names"))
        new(Tuple(atoms), charge)
    end
end

struct Adsorbate <: SpeciesRef
    phase::SurfacePhase
    id::Symbol
    sites::Int
    composition::Composition

    function Adsorbate(phase::SurfacePhase, id::Symbol; sites=1, kwargs...)
        sites isa Integer && sites > 0 ||
            throw(ArgumentError("$id sites must be a positive integer"))
        new(phase, id, sites, Composition(id; kwargs...))
    end
end

"A finite inventory local to one interface instance, in mol/m³."
struct Inventory <: SpeciesRef
    id::Symbol
    composition::Composition
    Inventory(id::Symbol; kwargs...) = new(id, Composition(id; kwargs...))
end

const SurfaceRef = Union{Vacancy,Adsorbate}
const GasRef = Union{Gas,Bath}
const LocalRef = Union{SurfaceRef,Inventory}

_id(ref::Gas) = Symbol(ref.species.name)
_id(v::Vacancy) = isnothing(v.phase.definition) ? :vacancy : Symbol(_vacancy_species(v).name)
_id(ref::Union{Adsorbate,Inventory,Bath}) = ref.id

_sites(::SpeciesRef) = 0
_sites(::Vacancy) = 1
_sites(ref::Adsorbate) = ref.sites

_elements(ref::Gas) = ref.species.elements
_elements(ref::Bath) = _elements(ref.gas)
_elements(v::Vacancy) = isnothing(v.phase.definition) ? Dict{String,Int}() : _vacancy_species(v).elements
_elements(ref::Union{Adsorbate,Inventory}) = Dict{String,Int}(ref.composition.atoms)

_charge(ref::Gas) = ref.charge
_charge(ref::Bath) = _charge(ref.gas)
_charge(v::Vacancy) = -get(_elements(v), "E", 0)
_charge(ref::Union{Adsorbate,Inventory}) = ref.composition.charge

_mass(ref::Gas) = _positive(ref.species.molecular_weight, ChemUnits.molmass,
                            "$(ref.species.name) molecular_weight")
_mass(ref::Bath) = _mass(ref.gas)
