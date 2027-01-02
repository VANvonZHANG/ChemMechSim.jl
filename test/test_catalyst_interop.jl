using Test
using ChemMechSim
using Catalyst

@testset "import_from_catalyst: Brusselator" begin
    rn = @reaction_network begin
        1.0, ∅ → X
        1.0, 2*X + Y → 3*X
        3.0, X → Y
        1.0, X → ∅
    end
    mech = import_from_catalyst(rn)

    @test length(mech.species) == 2
    @test sort([s.name for s in mech.species]) == ["X", "Y"]
    @test length(mech.reactions) == 4

    name2id = Dict(s.name => s.id for s in mech.species)
    @test name2id["X"] == 1 && name2id["Y"] == 2

    # reaction 3 (X -> Y) carries rate B = 3.0, first-order in X
    r3 = mech.reactions[3]
    @test collect(keys(r3.reactants)) == [name2id["X"]]
    @test r3.reactants[name2id["X"]] == 1.0
    @test r3.products == Dict(name2id["Y"] => 1.0)
    @test r3.kinetics.A == 3.0
    @test r3.kinetics.b == 0.0 && r3.kinetics.Ea == 0.0
end

@testset "import_from_catalyst: rejects non-numeric (parameter) rates" begin
    # k is not declared as a species → Catalyst makes it a parameter → symbolic rate.
    rn = @reaction_network begin
        k, ∅ → X
    end
    @test_throws ErrorException import_from_catalyst(rn)
end

@testset "Catalyst factorials follow the source network" begin
    rn = @reaction_network begin
        1.0, 2X + Y --> 3X
    end
    plain = @reaction_network begin
        @combinatoric_ratelaws false
        1.0, 2X + Y --> 3X
    end
    for (network, convention, expected) in ((rn, :chemmechsim, 12.), (rn, :catalyst, 6.),
                                           (plain, :chemmechsim, 12.), (plain, :catalyst, 12.))
        m = import_from_catalyst(network; rate_convention=convention)
        @test only(m.reactions).kinetics.A * 2^2 * 3 == expected
    end
    @test only(import_from_catalyst(rn).reactions).kinetics.A == 1
    @test_throws ArgumentError import_from_catalyst(rn; rate_convention=:other)
    direct = @reaction_network begin
        1.0, X => Y
    end
    @test_throws ErrorException import_from_catalyst(direct; rate_convention=:catalyst)
end
