# Mechanism: top-level pure-data aggregate. Pure Julia (no MTK dependency).
# Short name (not *Data) per the §14.2 three-tier convention: it is the main
# type users interact with. NOT the same abstraction as Catalyst's ReactionSystem
# (a symbolic system); this is a data record.

"""
    Mechanism(; species, reactions, thermo=ThermoDatabase(), elements=String[],
              gas_constant=R_GAS, reference_pressure=P_STD)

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
        new(species, reactions, thermo, elements, R, p, catalog)
    end
end

function Mechanism(; species::Vector{SpeciesData},
                     reactions::Vector{ReactionData},
                     thermo::ThermoDatabase=ThermoDatabase(),
                     elements::Vector{String}=String[],
                     gas_constant::Real=R_GAS, reference_pressure::Real=P_STD,
                     catalog::PhaseCatalog=PhaseCatalog())
    Mechanism(species, reactions, thermo, elements, gas_constant, reference_pressure, catalog)
end

"Robust species lookup by id. Uses findfirst rather than assuming species.id == 1-based
 index, so non-contiguous/non-1-based ids cannot silently look up the wrong species (review I2)."
function species_by_id(mech::Mechanism, sid::SpeciesID)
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
phases(m::Mechanism) = [m.gas_id; [link.phase for link in m.connections]]

function _surface(m, id)
    get(m.surfaces, String(id)) do
        throw(ArgumentError("unknown surface $id, phases: $(join(phases(m), ", "))"))
    end
end

"Return species for a selected phase in declaration order. The default is the gas."
species(m::Mechanism; phase=m.gas_id) =
    String(phase) == m.gas_id ? m.species : _surface(m, phase).species

"Return reaction rows for a selected phase in source order. The default is the gas."
reactions(m::Mechanism; phase=m.gas_id) =
    String(phase) == m.gas_id ? m.reactions : _surface(m, phase).reactions

function _require_gas_selection(m)
    isempty(m.surfaces) || throw(ArgumentError(
        "available surfaces: $(join(phases(m)[2:end], ", ")). Specify BatchReactor surfaces, " *
        "surfaces=[] for gas only, or load_mechanism(...; phase=$(repr(m.gas_id)))"))
end
