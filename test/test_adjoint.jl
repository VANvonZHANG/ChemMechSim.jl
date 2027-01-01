using Test
using ChemMechSim
using ChemMechSim: SpeciesData, ReactionData, ElementaryArrhenius, Irreversible
using ModelingToolkit
using ModelingToolkit: getname, parameters
using OrdinaryDiffEq

@testset "jac! dense branch (the adjoint call shape)" begin
    mech = ab_toy()
    r = BatchReactor(mech; mode=:kinetic, checks=false, name=:adjtest)
    prob = build_problem(r, Dict("A" => 1.0, "B" => 0.0), (0.0, 3.0); jac=true)

    sys = extract_system(r)
    ba = state_index.(Ref(sys), ["B", "A"])
    u = zeros(2)
    u[ba] = [0.7,0.3]
    p = prob.p
    # sparse path (forward-solver shape) — the reference:
    Js = copy(prob.f.jac_prototype)
    prob.f.jac(Js, u, p, 0.0)
    # dense path — THIS EXACT CALL was the 2026-10-08 probe's MethodError (SciMLSensitivity's
    # reverse pass allocates its own dense Matrix and hands it to f.jac):
    Jd = Matrix{Float64}(undef, 2, 2)
    prob.f.jac(Jd, u, p, 0.0)

    # 1. dense == sparse (bitwise by construction: fill-then-copyto!)
    @test Jd == Matrix(Js)
    # 2. == analytic Jacobian in [B,A] rows/cols:
    #    dB/dt = k1*A - k2*B;  dA/dt = -k1*A + k2*B;  k1=0.8, k2=0.3
    @test Jd[ba,ba] ≈ [-0.3  0.8;
                0.3 -0.8] atol = 1e-12
    # 3. p as a plain Vector goes through _parameter_vector in the SAME values
    #    (MTKParameters' first field is [k_2_A, k_1_A] = [0.3, 0.8]):
    Jd2 = Matrix{Float64}(undef, 2, 2)
    prob.f.jac(Jd2, u, flat_params(prob), 0.0)
    @test Jd2 == Jd
end

@testset "flat parameter helpers (the verified gradient channel)" begin
    mech = ab_toy()
    r = BatchReactor(mech; mode=:kinetic, checks=false, name=:adjtest)
    sys = extract_system(r)

    ba = state_index.(Ref(sys), ["B", "A"])
    order = [only(findall(p -> getname(p) == k, parameters(sys))) for k in (:k_2_A,:k_1_A)]
    for (name, prob) in (("fd(MTK)", build_problem(r, Dict("A"=>1.0,"B"=>0.0), (0.0,3.0); jac=false)),
                         ("sharded", build_problem(r, Dict("A"=>1.0,"B"=>0.0), (0.0,3.0); jac=true)))
        # 1. flat_params: plain Vector, parameters(sys) order — [k_2_A, k_1_A] = [0.3, 0.8]
        v0 = ChemMechSim.flat_params(prob)
        @test v0 isa Vector{Float64}
        @test v0[order] == [0.3, 0.8]
        @test length(v0) == length(parameters(sys))

        # 2. flat_to_mtk: same-type p; the generated rhs consumes it with CORRECT values.
        #    (A raw Vector fed to the sharded rhs is SILENTLY WRONG — probe 2026-10-09,
        #    du = ∓0.12 vs correct ±0.03 at u=[B,A]=[0.7,0.3]. This pins the fix.)
        pmtk = ChemMechSim.flat_to_mtk(prob, v0)
        @test pmtk isa typeof(prob.p)
        du = zeros(2)
        u = zeros(2)
        u[ba] = [0.7,0.3]
        prob.f(du, u, pmtk, 0.0)
        @test du[ba] ≈ [0.03, -0.03] atol = 1e-12     # [dB, dA] = [k1·A−k2·B, −k1·A+k2·B]

        # 3. length guard
        @test_throws DimensionMismatch ChemMechSim.flat_to_mtk(prob, [1.0])
    end

    # 4. end-to-end remake channel on the SHARDED path vs the closed form
    #    A(t) = ss + (A0−ss)e^{−(k1+k2)t}, ss = k2/(k1+k2) (N = A0+B0 = 1)
    prob = build_problem(r, Dict("A"=>1.0,"B"=>0.0), (0.0,3.0); jac=true)
    rates = flat_params(prob)
    rates[order] = [0.5, 0.2]
    goldA(t; k1=0.8, k2=0.3, A0=1.0, N=1.0) = (s = k1 + k2; ss = k2/s*N; ss + (A0-ss)*exp(-s*t))
    sol = solve(remake(prob, p = ChemMechSim.flat_to_mtk(prob, rates)),   # k2=0.5, k1=0.2
                FBDF(autodiff = false); reltol=1e-10, abstol=1e-12, saveat=[3.0])
    @test sol.u[end][ba] ≈ [1 - goldA(3.0; k1=0.2, k2=0.5), goldA(3.0; k1=0.2, k2=0.5)] rtol = 1e-8
end

@testset "state_index (the [B,A] order trap)" begin
    sys = extract_system(BatchReactor(ab_toy(); mode=:kinetic, checks=false, name=:adjtest))
    for name in ("A","B")
        i = state_index(sys, name)
        @test getname(unknowns(sys)[i]) == Symbol("n_", name)
    end
    @test_throws KeyError ChemMechSim.state_index(sys, "NOPE")
end
