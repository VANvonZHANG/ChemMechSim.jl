# Mechanism: top-level pure-data aggregate. Pure Julia (no MTK dependency).
# Short name (not *Data) per the §14.2 three-tier convention: it is the main
# type users interact with. NOT the same abstraction as Catalyst's ReactionSystem
# (a symbolic system); this is a data record.

"""
    Mechanism(; species, reactions, thermo=ThermoDatabase(), elements=String[],
              gas_constant=R_GAS, reference_pressure=P_STD)

Top-level pure-data aggregate of a gas-phase mechanism: `species::Vector{SpeciesData}`,
`reactions::Vector{ReactionData}`, an optional NASA-coefficient `thermo::ThermoDatabase`,
and the `elements` list used by element-conservation validation. Build programmatically,
import from Catalyst (`import_from_catalyst`), or parse Cantera-YAML (`load_mechanism`);
lower with `lower_to_mtk` / `BatchReactor`.

# Example
mech = Mechanism(species=[spA, spB],
                 reactions=[ReactionData(reactants=Dict(1 => 1.0), products=Dict(2 => 1.0),
                                         kinetics=ElementaryArrhenius(0.5, 0.0, 0.0))])
"""
struct Mechanism
    species::Vector{SpeciesData}
    reactions::Vector{ReactionData}
    thermo::ThermoDatabase           # NASA-coefficient store (may be empty)
    elements::Vector{String}         # element list (for element-conservation checks)
    gas_constant::Float64            # J/(mol K)
    reference_pressure::Float64      # Pa, thermodynamic standard state, not reactor pressure

    function Mechanism(species, reactions, thermo, elements, gas_constant=R_GAS, reference_pressure=P_STD)
        R, p = Float64(gas_constant), Float64(reference_pressure)
        isfinite(R) && R > 0 || throw(ArgumentError("gas_constant must be finite and positive"))
        isfinite(p) && p > 0 || throw(ArgumentError("reference_pressure must be finite and positive"))
        new(species, reactions, thermo, elements, R, p)
    end
end

function Mechanism(; species::Vector{SpeciesData},
                     reactions::Vector{ReactionData},
                     thermo::ThermoDatabase=ThermoDatabase(),
                     elements::Vector{String}=String[],
                     gas_constant::Real=R_GAS, reference_pressure::Real=P_STD)
    Mechanism(species, reactions, thermo, elements, gas_constant, reference_pressure)
end

"Robust species lookup by id. Uses findfirst rather than assuming species.id == 1-based
 index, so non-contiguous/non-1-based ids cannot silently look up the wrong species (review I2)."
function species_by_id(mech::Mechanism, sid::SpeciesID)
    idx = findfirst(sp -> sp.id == sid, mech.species)
    idx === nothing && error("species_by_id: no species with id $sid in this Mechanism.")
    return mech.species[idx]
end
