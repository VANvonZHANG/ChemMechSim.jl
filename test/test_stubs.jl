using Test
using ChemMechSim
using ChemMechSim: generate_jacobian

@testset "generate_jacobian: exports standalone Jacobian code" begin
    a = SpeciesData(id=1, name="A"); b = SpeciesData(id=2, name="B")
    rxn = ReactionData(reactants=Dict(1=>1.0), products=Dict(2=>1.0),
                       kinetics=ElementaryArrhenius(1.0, 0.0, 0.0))
    mech = Mechanism(species=[a, b], reactions=[rxn])
    sys = extract_system(BatchReactor(mech))
    iA, iB = state_index(sys, "A"), state_index(sys, "B")
    expected = zeros(2, 2)
    expected[iA, iA] = -2.0
    expected[iB, iA] = 2.0
    for sparse in (false, true)
        code = generate_jacobian(sys; sparse)
        @test code isa Union{String,Expr}
        jac = Core.eval(@__MODULE__, code isa String ? Meta.parse(code) : code)
        @test Base.invokelatest(jac, ones(2), [2.0], [0.0]) == expected
    end
    @test typeof(generate_jacobian(BatchReactor(mech))) <: Union{String,Expr}
end

@testset "ValidationReport default" begin
    rep = ValidationReport()
    @test isempty(rep.errors) && isempty(rep.warnings) && isempty(rep.info)
end
