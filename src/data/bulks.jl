"Common type of homogeneous bulk phases and interfaces."
abstract type AbstractPhase end

"A well-mixed phase with its own volume."
abstract type AbstractBulkPhase <: AbstractPhase end

"Common type of bulk phases, including `Interfaces.GasPhase`."
const BulkPhase = AbstractBulkPhase

"A phase whose geometry is an interface."
abstract type AbstractInterfacePhase <: AbstractPhase end

function _phase_id(id, label)
    id isa Union{Symbol,AbstractString} && !isempty(strip(String(id))) ||
        throw(ArgumentError("$label requires a nonempty name, got $id"))
    return Symbol(id)
end

function _species_ids(id, species)
    ids = Set(s.id for s in species)
    length(ids) == length(species) && allunique(s.name for s in species) &&
        all(s -> !isempty(strip(s.name)), species) ||
        throw(ArgumentError("phase $id requires unique species ids and nonempty unique names"))
    return ids
end

struct _BulkDefinition{K} <: AbstractBulkPhase
    id::Symbol
    species::Vector{SpeciesData}
    reactions::Vector{ReactionData}
    state::NamedTuple
    standard_concentration::Union{Nothing,Float64}

    function _BulkDefinition{K}(id; species, reactions=ReactionData[], state=(;),
                                standard_concentration=nothing) where K
        name = _phase_id(id, "phase id")
        isempty(species) && throw(ArgumentError("phase $id needs at least one species"))
        ids = _species_ids(id, species)
        for (j, rx) in enumerate(reactions)
            for side in (rx.reactants, rx.products, rx.meta.orders, rx.meta.reverse_orders), sid in keys(side)
                sid in ids || throw(ArgumentError("phase $id reaction $j references unknown species id $sid"))
            end
        end
        c0 = isnothing(standard_concentration) ? nothing :
            Interfaces._positive(standard_concentration, ChemUnits.conc, "$id standard_concentration")
        new{K}(name, collect(SpeciesData, species), collect(ReactionData, reactions), deepcopy(state), c0)
    end
end

"Define a liquid with `LiquidPhase(id; species, reactions=[], state=(;))`."
const LiquidPhase = _BulkDefinition{:liquid}

"Define a homogeneous solid with the same arguments as `LiquidPhase`."
const SolidPhase = _BulkDefinition{:solid}

"Define a well-mixed region with the same arguments as `LiquidPhase`."
const GenericBulkPhase = _BulkDefinition{:bulk}

struct _BulkInstance
    id::Symbol
    phase::Symbol
    state::NamedTuple
end
