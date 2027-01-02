"""
    Mechanism(; bulks)
    Mechanism(mech; bulks)
    Mechanism(; species, reactions, bulks=[], gas_id="gas", thermo=ThermoDatabase(), elements=String[],
              gas_constant=R_GAS, reference_pressure=P_STD)

Omit both gas arrays to define a gas-free mechanism. Supply `bulks` to add
non-gas definitions to a new or existing mechanism.
The gas fields `species`, `reactions`, `thermo` and `elements` describe the shared gas.
For mechanisms read by `load_mechanism`, query `phases(mech)`, `species(mech; phase)`
and `reactions(mech; phase)`. The catalog exposes `phase_models`, `connections`,
`surfaces`, initial states and source records before any reactor is built.
Install surface instances and geometry on a `BatchReactor`.

# Example
mech = Mechanism(species=[spA, spB],
                 reactions=[ReactionData(reactants=Dict(1 => 1.0), products=Dict(2 => 1.0),
                                         kinetics=ElementaryArrhenius(0.5, 0.0, 0.0))])
"""
struct Mechanism
    species::Vector{SpeciesData}
    reactions::Vector{ReactionData}
    thermo::ThermoDatabase
    elements::Vector{String}         # element list (for element-conservation checks)
    gas_constant::Float64            # J/(mol K)
    reference_pressure::Float64      # Pa, thermodynamic standard state, not reactor pressure

    catalog::PhaseCatalog

    function Mechanism(species, reactions, thermo, elements, gas_constant=R_GAS,
                       reference_pressure=P_STD, catalog=PhaseCatalog())
        R, p = Float64(gas_constant), Float64(reference_pressure)
        isfinite(R) && R > 0 || throw(ArgumentError("gas_constant must be finite and positive"))
        isfinite(p) && p > 0 || throw(ArgumentError("reference_pressure must be finite and positive"))
        if isnothing(catalog.gas_id)
            isempty(species) && isempty(reactions) && isempty(catalog.surfaces) ||
                throw(ArgumentError("gas species, reactions and surfaces require a gas phase"))
            isempty(catalog.bulks) && throw(ArgumentError("expected at least one bulk phase"))
        else
            _phase_id(catalog.gas_id, "gas phase id")
            _species_ids(catalog.gas_id, species)
        end
        new(species, reactions, thermo, elements, R, p, catalog)
    end
end

function _add_bulks(catalog, bulks)
    isempty(bulks) && return catalog
    result = deepcopy(catalog)
    for phase in bulks
        phase isa _BulkDefinition || throw(ArgumentError("bulks requires non-gas phase definitions"))
        id = String(phase.id)
        haskey(result.phase_models, id) && throw(ArgumentError("duplicate phase id $id"))
        result.phase_models[id] = "concentration"
        push!(result.bulks, phase)
    end
    return result
end

function Mechanism(; species=nothing, reactions=nothing, bulks=(), gas_id="gas",
                     thermo::ThermoDatabase=ThermoDatabase(), elements::Vector{String}=String[],
                     gas_constant::Real=R_GAS, reference_pressure::Real=P_STD,
                     catalog::PhaseCatalog=PhaseCatalog(; gas_id=isnothing(species) ? nothing : String(gas_id)))
    isnothing(species) == isnothing(reactions) ||
        throw(ArgumentError("supply both gas species and reactions or omit both"))
    Mechanism(something(species, SpeciesData[]), something(reactions, ReactionData[]),
              thermo, elements, gas_constant, reference_pressure, _add_bulks(catalog, bulks))
end

function Mechanism(m::Mechanism; bulks)
    Mechanism(m.species, m.reactions, m.thermo, m.elements, m.gas_constant,
              m.reference_pressure, _add_bulks(m.catalog, bulks))
end

"Robust species lookup by id. Uses findfirst rather than assuming species.id == 1-based
 index, so non-contiguous/non-1-based ids cannot silently look up the wrong species (review I2)."
function species_by_id(mech::Union{Mechanism,_BulkDefinition}, sid::SpeciesID)
    idx = findfirst(sp -> sp.id == sid, mech.species)
    idx === nothing && error("species_by_id: no species with id $sid in this Mechanism.")
    return mech.species[idx]
end


function Base.getproperty(m::Mechanism, key::Symbol)
    key in fieldnames(PhaseCatalog) && return getfield(getfield(m, :catalog), key)
    return getfield(m, key)
end
Base.propertynames(::Mechanism, private::Bool=false) = (fieldnames(Mechanism)..., fieldnames(PhaseCatalog)...)

"Return phase IDs in declaration order, starting with the shared gas."
function phases(m::Mechanism)
    ids = isnothing(m.gas_id) ? String[] : [m.gas_id]
    append!(ids, String(p.id) for p in m.bulks)
    append!(ids, link.phase for link in m.connections)
    return ids
end

function _surface(m, id)
    get(m.surfaces, String(id)) do
        throw(ArgumentError("unknown surface $id, phases: $(join(phases(m), ", "))"))
    end
end

function _definition(m, phase)
    if isnothing(phase)
        !isnothing(m.gas_id) && return m
        length(m.bulks) == 1 && return only(m.bulks)
        throw(ArgumentError("ambiguous phase, choose one of $(join(phases(m), ", "))"))
    end
    id = String(phase)
    id == m.gas_id && return m
    for p in m.bulks
        String(p.id) == id && return p
    end
    haskey(m.surfaces, id) && return m.surfaces[id]
    throw(ArgumentError("unknown phase $id, choose one of $(join(phases(m), ", "))"))
end

"""
    species(mech[, name]; phase=nothing)

Return the ordered species or look up one original name in a phase.
The default is the gas, or the sole bulk phase in a gas-free mechanism.
"""
species(m::Mechanism; phase=nothing) = _definition(m, phase).species

function species(m::Mechanism, name::Union{Symbol,AbstractString}; phase=nothing)
    candidates = species(m; phase)
    i = findfirst(sp -> sp.name == String(name), candidates)
    isnothing(i) && throw(ArgumentError("phase $phase has no species $name"))
    return candidates[i]
end

"Return reaction rows in source order. Phase selection follows `species`."
reactions(m::Mechanism; phase=nothing) = _definition(m, phase).reactions

function _require_gas_selection(m)
    isnothing(m.gas_id) && throw(ArgumentError("a gas phase is required, use BatchReactor for non-gas phases"))
    isempty(m.surfaces) || throw(ArgumentError(
        "available surfaces: $(join((s.phase for s in m.connections), ", ")). Specify BatchReactor surfaces, " *
        "surfaces=[] for gas only, or load_mechanism(...; phase=$(repr(m.gas_id)))"))
    isempty(m.bulks) || throw(ArgumentError("use BatchReactor to select bulk instances"))
end

"""
    bulk_instances(mech; gas, bulks)

Resolve installation requests in gas-first order. Each named tuple selects a
phase and optionally an instance ID. Repeated phases require explicit IDs.
Each result owns a copy of its instance inputs in `state`.
"""
function bulk_instances(m::Mechanism;
        gas=isnothing(m.gas_id) ? nothing : (phase=m.gas_id,),
        bulks=[(phase=p.id,) for p in m.bulks])
    result = _BulkInstance[]
    ids = Set{Symbol}()
    implicit = Set{Symbol}()
    function install(spec, isgas)
        spec isa NamedTuple && haskey(spec, :phase) ||
            throw(ArgumentError("expected an instance with a phase"))
        phase = _phase_id(spec.phase, "phase")
        def = _definition(m, phase)
        (isgas ? def === m : def isa _BulkDefinition) ||
            throw(ArgumentError("phase $phase is incompatible with $(isgas ? "gas" : "bulks")"))
        id = _phase_id(get(spec, :id, phase), "instance id for $phase")
        id in ids && throw(ArgumentError("duplicate instance id $id"))
        if !haskey(spec, :id)
            push!(implicit, phase)
        end
        phase in implicit && any(i -> i.phase == phase, result) &&
            throw(ArgumentError("repeated phase $phase needs explicit instance ids"))
        push!(ids, id)
        state = Base.structdiff(spec, (; id, phase))
        push!(result, _BulkInstance(id, phase, deepcopy(state)))
    end
    isnothing(gas) || install(gas, true)
    for spec in bulks
        install(spec, false)
    end
    isempty(result) && throw(ArgumentError("install at least one bulk instance"))
    return result
end
