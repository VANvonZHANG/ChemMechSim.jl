using Test
using ChemMechSim
using ChemMechSim: SpeciesData, ReactionData, ElementaryArrhenius, Irreversible
using ModelingToolkit
using ModelingToolkit: getname, parameters
using OrdinaryDiffEq, LinearSolve, ADTypes, SciMLSensitivity, Zygote, ForwardDiff

const SOLVER = FBDF(autodiff = ADTypes.AutoFiniteDiff(), linsolve = LUFactorization())

function A_of(t, k1, k2; A0 = 1.0, N = 1.0)
    s = k1 + k2
    ss = k2 / s * N
    return ss + (A0 - ss) * exp(-s * t)
end
const TF = 3.0
mech = ab_toy()
r = BatchReactor(mech; mode=:kinetic, checks=false, name=:adjgold, volume=0.002)
sys = extract_system(r)
iA, iB = state_index.(Ref(sys), ["A","B"])
ik1, ik2 = [only(findall(p -> getname(p) == k, parameters(sys))) for k in (:k_1_A,:k_2_A)]
probs = (("fd(MTK)", build_problem(r, Dict("A"=>1.0, "B"=>0.0), (0.0, TF); jac = false)),
         ("sharded", build_problem(r, Dict("A"=>1.0, "B"=>0.0), (0.0, TF); jac = true)))

@testset "adjoint golden: u₀ gradient" begin
    for (name, prob) in probs
        G(u0v) = (sol = solve(remake(prob, u0 = u0v), SOLVER;
                              reltol = 1e-10, abstol = 2e-15, saveat = [TF],
                              sensealg = InterpolatingAdjoint());
                  sol.u[end][iA])
        g = Zygote.gradient(G, prob.u0)[1]
        @test isapprox(g, ForwardDiff.gradient(u0 -> A_of(TF,0.8,0.3; A0=u0[iA],N=sum(u0)), prob.u0); rtol = 1e-5)
        # one pinned literal from the 2026-10-08 probe (fd path, 4 digits):
        name == "fd(MTK)" && (@test g[iB] ≈ 0.2626 atol = 1e-3; @test g[iA] ≈ 0.2997 atol = 1e-3)
    end
end

@testset "adjoint golden: parameter gradient via flat channel" begin
    for (name, prob) in probs
        v0 = ChemMechSim.flat_params(prob)
        G(v) = (sol = solve(remake(prob, p = ChemMechSim.flat_to_mtk(prob, v)), SOLVER;
                            reltol = 1e-10, abstol = 2e-15, saveat = [TF],
                            sensealg = InterpolatingAdjoint());
                sol.u[end][iA])
        gold_p = ForwardDiff.gradient(v -> A_of(TF, v[ik1], v[ik2]), v0)
        g = Zygote.gradient(G, v0)[1] ./ state_layout(r).volume
        @test isapprox(g, gold_p; rtol = 1e-5)
        name == "fd(MTK)" && (@test g[ik2] ≈ 0.556299094 atol = 1e-6;
                              @test g[ik1] ≈ -0.319261663 atol = 1e-6)
    end
end
