module HydrogenWallTests

using Test
include(joinpath(@__DIR__, "..", "..", "examples", "interfaces", "wall.jl"))

@testset "Closed hydrogen and oxygen mechanism with a wall" begin
    (; gas, model, sol, Hs, v) = hydrogen_wall()
    sys = extract_system(model)
    @test length(gas.reactions) == 29
    @test sol.u[end][state_index(sys, "OH")] > 0
    ih, iv = state_index(model, :wall, Hs), state_index(model, :wall, v)
    @test sol.u[end][ih] > 0
    rows = [state_index(sys, sp.name) for sp in gas.species]
    for elem in ("H", "O")
        counts = [get(sp.elements, elem, 0) for sp in gas.species]
        atoms(u) = sum(counts .* u[rows]) + (elem == "H" ? u[ih] : 0.0)
        @test all(u -> isapprox(atoms(u), atoms(first(sol.u)); rtol=1e-8), sol.u)
    end
    @test all(u -> isapprox(u[iv] + u[ih], 2.7063e-5; rtol=1e-8), sol.u)
end

end
