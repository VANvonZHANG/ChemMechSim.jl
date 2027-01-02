struct RowSource
    file::String
    section::String
    index::Int
    id::String
    equation::String
end

struct PhaseConnection
    phase::String
    adjacent::Vector{String}
    source::String
end

function _check_references(ids, connections)
    for link in connections, id in (link.phase, link.adjacent...)
        id in ids || throw(ArgumentError("$(link.source) $(link.phase) adjacent-phases: unknown phase $id"))
    end
end

function _check_physics(models, links)
    for link in links
        id = link.phase
        models[id] == "ideal-surface" && length(link.adjacent) == 1 &&
            models[only(link.adjacent)] == "ideal-gas" && continue
        partners = join(["$p ($(models[p]))" for p in link.adjacent], ", ")
        throw(ArgumentError("$(link.source) $id ($(models[id])) adjacent-phases [$partners]: " *
            "only an ideal-surface with one ideal-gas is supported"))
    end
end

const PhaseSpecies = Tuple{String,SpeciesID}
const CoverageParameters = Tuple{Float64,Float64,NTuple{4,Float64}}

struct SurfaceReaction
    source::RowSource
    reactants::Dict{PhaseSpecies,Float64}
    products::Dict{PhaseSpecies,Float64}
    orders::Dict{PhaseSpecies,Float64}
    reversible::Bool
    duplicate::Bool
    A::Float64
    b::Float64
    Ea::Float64
    sticking::Union{Nothing,PhaseSpecies}
    motz_wise::Bool
    coverage::Dict{PhaseSpecies,CoverageParameters}
end

struct SurfaceDefinition
    id::String
    species::Vector{SpeciesData}
    sites::Vector{Int}
    site_density::Float64
    vacancy::Union{Nothing,Int}
    reactions::Vector{SurfaceReaction}
    state::Dict{String,Any}
    source::String
end

Base.@kwdef struct PhaseCatalog
    gas_id::Union{Nothing,String} = "gas"
    phase_models::Dict{String,String} = isnothing(gas_id) ? Dict() : Dict(gas_id=>"ideal-gas")
    bulks::Vector{_BulkDefinition} = _BulkDefinition[]
    gas_state::Dict{String,Any} = Dict()
    gas_source::String = ""
    gas_rows::Vector{RowSource} = RowSource[]
    surfaces::Dict{String,SurfaceDefinition} = Dict()
    connections::Vector{PhaseConnection} = PhaseConnection[]
    excluded::Dict{String,Vector{Pair{RowSource,String}}} = Dict()
    species_sources::Dict{PhaseSpecies,RowSource} = Dict()
    reference_pressures::Dict{PhaseSpecies,Float64} = Dict()
end
