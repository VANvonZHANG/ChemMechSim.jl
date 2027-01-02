module BulkPhaseTests
using Test, ChemMechSim, ChemMechSim.Interfaces

const a = SpeciesData(id=17, name="A", molecular_weight=0.012)
const b = SpeciesData(id=3, name="B", molecular_weight=0.012)
const oil_a = SpeciesData(id=17, name="A", molecular_weight=0.024)
const convert_ab = ReactionData(reactants=Dict(17=>1.0), products=Dict(3=>1.0),
                                kinetics=ElementaryArrhenius(0.02, 0, 0))
const aq = LiquidPhase(:aq; species=[a,b], reactions=[convert_ab],
                       state=(temperature=298.15, amounts=Dict(:A=>0.002)))
const oil = LiquidPhase(:oil; species=[oil_a])

@testset "Phase-local names and reaction indices without gas" begin
    @test GasPhase <: AbstractBulkPhase
    @test AbstractBulkPhase <: AbstractPhase
    @test SurfacePhase <: AbstractInterfacePhase
    @test AbstractInterfacePhase <: AbstractPhase
    @test all(p -> p isa BulkPhase, (aq, SolidPhase(:s; species=[a]),
                                    GenericBulkPhase(:other; species=[a])))
    m = Mechanism(; bulks=[aq])
    @test isnothing(m.gas_id)
    @test phases(m) == ["aq"]
    @test [s.id for s in species(m)] == [17,3]
    @test only(reactions(m)).products == Dict(3=>1.0)
    @test species(m, :A).molecular_weight == 0.012
    @test_throws ArgumentError species(m; phase=:gas)

    both = Mechanism(; bulks=[oil,aq])
    @test phases(both) == ["oil","aq"]
    @test species(both, "A"; phase=:oil).molecular_weight == 0.024
    @test species(both, :A; phase="aq").molecular_weight == 0.012
    @test isempty(reactions(both; phase=:oil))
    @test only(reactions(both; phase=:aq)).reactants == Dict(17=>1.0)
    @test_throws ArgumentError species(both)
    @test_throws ArgumentError reactions(both)
    @test_throws ArgumentError species(both, :B; phase=:oil)
    @test_throws ArgumentError GasPhase(:air, m)
    @test_throws ArgumentError gas_rates(m, Float64[], 298.15)
    @test_throws ArgumentError Mechanism(; bulks=[])
    @test_throws ArgumentError Mechanism(; bulks=[aq,aq])
    @test_throws ArgumentError LiquidPhase(""; species=[a])
    @test_throws ArgumentError LiquidPhase(:bad; species=[a,SpeciesData(id=3, name="A")])
    @test_throws ArgumentError LiquidPhase(:bad; species=[a,b,SpeciesData(id=3, name="C")])
    @test_throws ArgumentError LiquidPhase(:bad; species=[a], reactions=[convert_ab])
end

@testset "Validation uses each phase's own species" begin
    wrong = [SpeciesData(id=17, name="A", elements=Dict("C"=>1)),
             SpeciesData(id=3, name="B", elements=Dict("C"=>2))]
    m = Mechanism(; bulks=[aq, LiquidPhase(:bad; species=wrong, reactions=[convert_ab])])
    @test occursin("bad", only(validate(m).errors))
end

@testset "Independent installations and unique instance IDs" begin
    m = Mechanism(; species=[oil_a], reactions=ReactionData[], gas_id=:g, bulks=[aq])
    @test_throws ArgumentError Mechanism(; species=[a,SpeciesData(id=4, name="A")],
                                          reactions=ReactionData[], bulks=[aq])
    @test_throws ArgumentError Mechanism(; species=[a,SpeciesData(id=17, name="X")],
                                          reactions=ReactionData[], bulks=[aq])
    @test phases(m) == ["g","aq"]
    @test species(m, :A).molecular_weight == 0.024
    @test isempty(reactions(m))
    gas = (phase=:g, id=:air)
    initial = Dict(:A=>0.001)
    drops = [(phase=:aq, id=:fine, amounts=initial), (phase=:aq, id=:coarse, amounts=initial)]
    bound = bulk_instances(m; gas, bulks=drops)
    @test [(i.id,i.phase) for i in bound] == [(:air,:g), (:fine,:aq), (:coarse,:aq)]
    bound[2].state.amounts[:A] = 0.0
    @test bound[3].state.amounts[:A] == 0.001
    @test initial[:A] == 0.001
    again = bulk_instances(m; gas, bulks=reverse(drops))
    @test [i.id for i in again] == [:air,:coarse,:fine]
    @test again[3].state.amounts[:A] == 0.001
    liquid = Mechanism(; bulks=[aq])
    @test only(bulk_instances(liquid; bulks=[(phase=:aq,)])).id == :aq
    @test_throws ArgumentError bulk_instances(liquid; gas, bulks=drops)
    @test_throws ArgumentError bulk_instances(m; gas, bulks=[(phase=:g, id=:other)])
    @test_throws ArgumentError bulk_instances(m; gas, bulks=[(phase=:aq, id=:air)])
    @test_throws ArgumentError bulk_instances(m; gas, bulks=[drops[1], drops[1]])
    @test_throws ArgumentError bulk_instances(m; gas, bulks=[drops[1], (phase=:aq,)])
    @test_throws ArgumentError bulk_instances(m; gas, bulks=[(phase=:unknown,)])
end

@testset "Extending a Cantera mechanism preserves gas and surface order" begin
    original = load_mechanism(joinpath(@__DIR__, "..", "examples", "mechanism", "ptcombust.yaml"))
    names = [s.name for s in original.species]
    rows = [(r.reactants,r.products) for r in original.reactions]
    mixed = Mechanism(original; bulks=[aq,oil])
    @test phases(original) == ["gas","Pt_surf"]
    @test phases(mixed) == ["gas","aq","oil","Pt_surf"]
    @test [s.name for s in species(mixed)] == names
    @test [(r.reactants,r.products) for r in reactions(mixed)] == rows
    @test length(reactions(mixed; phase=:Pt_surf)) == 24
    @test_throws ArgumentError Mechanism(original; bulks=[LiquidPhase(:gas; species=[a])])
    @test_throws ArgumentError Mechanism(original; bulks=[LiquidPhase(:Pt_surf; species=[a])])
end
end
