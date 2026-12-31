module M7Thermo

using Test, ChemMechSim, ForwardDiff

function mixed_gas(thermo)
    mktempdir() do dir
        file = joinpath(dir, "gas.yaml")
        write(file, """
        units: {quantity: mol, energy: kJ}
        phases:
        - name: gas
          thermo: ideal-gas
          elements: [H]
          species: [A, B, C, D]
          kinetics: gas
          reactions: all
        species:
        - name: A
          composition: {H: 2}
          thermo: $thermo
        - name: B
          composition: {H: 2}
          thermo:
            model: NASA9
            temperature-ranges: [200, 500, 1000, 3000]
            data:
            - [0, 0, 2, 0.0001, 0, 0, 0, 0, 0]
            - [0, 0, 3, 0, 0, 0, 0, 0, 0]
            - [0, 0, 4, 0, 0, 0, 0, 0, 0]
        - name: C
          composition: {H: 2}
          thermo:
            model: Shomate
            temperature-ranges: [200, 500, 3000]
            data: [[20, 0.25, 0, 0, 0, 0, 0], [30, 0, 0, 0, 0, 0, 0]]
        - name: D
          composition: {H: 2}
          thermo: {model: constant-cp, T0: 300 K, h0: 10, s0: 12 J/mol/K, cp0: 0.02}
        reactions:
        - equation: A + B <=> C + D
          rate-constant: {A: 1.0, b: 0, Ea: 0}
        """)
        load_mechanism(file; convention=:cantera)
    end
end

@testset "Mixed gas thermo and automatic reverse derivatives" begin
    m = mixed_gas("{model: piecewise-Gibbs, h0: 10, data: {200: 0, 298.15: -4, 800: -40}}")
    a, b, c, d = getproperty.(m.species, :thermo)
    @test cp(m, :B, 600.) ≈ 3R_SI rtol=1e-12
    @test enthalpy(m, "D", 300.) ≈ 10000.0 rtol=1e-12
    @test entropy(m, "D", 300.) ≈ 12.0 rtol=1e-12
    @test gibbs(m, "D", 300.) ≈ 6400.0 rtol=1e-12
    @test_throws ArgumentError cp(m, :E, 300.)
    @test_throws DomainError cp(m, :A, 0.)
    @test cp_over_R.(Ref(b), [499.99, 500, 500.01, 999.99, 1000, 1000.01]) ≈
        [2.049999, 3, 3, 3, 4, 4] rtol=1e-12
    @test cp_molar.(Ref(c), [499.99, 500, 500.01]) ≈
        [20.1249975, 20.125, 30] rtol=1e-12
    @test h_molar(d, 300.0) ≈ 10000.0 rtol=1e-12
    @test s_molar(d, 300.0) ≈ 12.0 rtol=1e-12
    @test cp_molar(d, 400.0) ≈ 20.0 rtol=1e-12
    @test h_molar(a, 298.15) ≈ 10000.0 rtol=1e-12
    @test g_molar(a, 200.0) ≈ 0 atol=1e-10
    @test g_molar(a, 800.0) ≈ -40000.0 rtol=1e-12
    @test cp_molar(a, 298.15) ≈ cp_molar(a, 250.0)
    @test cp_molar(a, 298.15) != cp_molar(a, 310.0)
    kc = KcData(only(m.reactions), m)
    for T in (240., 400., 700., 1100.)
        for th in (a, b, c, d)
            dh = ForwardDiff.derivative(t -> h_molar(th, t; R=m.gas_constant), T)
            @test dh ≈ cp_molar(th, T; R=m.gas_constant) rtol=1e-12
        end
        dK = ForwardDiff.derivative(t -> equilibrium_constant(kc, t), T)
        @test equilibrium_constant_dT(kc, T) ≈ dK rtol=1e-12
    end
    @test isempty(validate(m; config=convenience_config(:adiabatic_constV)).errors)
    reactor = BatchReactor(m; mode=:adiabatic_constV, checks=true)
    initial = Dict("T"=>400., "A"=>0.2, "B"=>0.3, "C"=>0.4, "D"=>0.1)
    problem = build_problem(reactor, initial, (0., 0.1); jac_strategy=:reaction_sharded)
    jac = copy(problem.f.jac_prototype)
    problem.f.jac(jac, problem.u0, problem.p, 0.)
    automatic = ForwardDiff.jacobian(problem.u0) do u
        du = similar(u)
        problem.f(du, u, problem.p, 0.)
        return du
    end
    @test all(isapprox.(Matrix(jac), automatic; rtol=1e-10, atol=1e-11))
    @test_throws ArgumentError mixed_gas("{model: piecewise-Gibbs, data: {200: -5, 400: -10}}")
    @test_throws ArgumentError mixed_gas("{model: NASA9, temperature-ranges: [300, 900], data: [[1,2]]}")
    @test_throws ArgumentError mixed_gas("{model: constant-cp, cp0: 15 J/mol}")
end
end
