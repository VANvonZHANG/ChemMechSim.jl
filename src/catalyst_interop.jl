# Catalyst interoperability: import a Catalyst ReactionSystem (mass-action,
# numeric-rate subset) as a ChemMechSim Mechanism.
#
# Catalyst v16 exports no accessor functions for Reaction fields, so we read the
# documented fields directly: r.rate, r.substrates, r.substoich, r.products,
# r.prodstoich, r.only_use_rate. Only reactions with a plain numeric rate law are
# converted (→ ElementaryArrhenius(rate, 0, 0)); symbolic/parameter rates and
# only_use_rate reactions are deferred to a later phase.

using Catalyst
using ModelingToolkit: getname

"Name of a Catalyst/MTK species symbol, as a String."
_species_name(s) = String(getname(s))

"""
    import_from_catalyst(rn; rate_convention=:chemmechsim)

Import numeric mass-action rates. The default uses the coefficients as supplied.
With `:catalyst`, divide each rate by the reactant factorials when the network
enables combinatoric rate laws.
"""
function import_from_catalyst(rn; rate_convention=:chemmechsim)
    rate_convention in (:chemmechsim, :catalyst) ||
        throw(ArgumentError("rate_convention must be :chemmechsim or :catalyst"))
    combinatoric = rate_convention === :catalyst && Catalyst.get_combinatoric_ratelaws(rn)
    sps = Catalyst.species(rn)
    species_data = [SpeciesData(id=i, name=_species_name(s)) for (i, s) in enumerate(sps)]
    name_to_id = Dict(_species_name(s) => i for (i, s) in enumerate(sps))
    reactions = ReactionData[]
    for r in Catalyst.reactions(rn)
        r.only_use_rate &&
            error("import_from_catalyst: only_use_rate reactions are not supported.")
        kval = try
            Float64(r.rate)
        catch _
            error("import_from_catalyst: non-numeric rate law ($(r.rate)) is not supported; " *
                  "use plain numeric rate constants.")
        end
        if combinatoric
            for ν in r.substoich
                ν isa Integer || throw(ArgumentError("combinatoric rates require integer stoichiometry"))
                kval /= factorial(ν)
            end
        end
        reactants = Dict{SpeciesID,Float64}(
            name_to_id[_species_name(s)] => Float64(nu)
            for (s, nu) in zip(r.substrates, r.substoich))
        products = Dict{SpeciesID,Float64}(
            name_to_id[_species_name(s)] => Float64(nu)
            for (s, nu) in zip(r.products, r.prodstoich))
        push!(reactions, ReactionData(reactants=reactants, products=products,
                                      kinetics=ElementaryArrhenius(kval, 0.0, 0.0)))
    end
    return Mechanism(species=species_data, reactions=reactions)
end
