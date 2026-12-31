module ConventionTests
using Test, ChemMechSim
using ForwardDiff
using ModelingToolkit: @parameters

@testset "Thermodynamic constants are local to a mechanism" begin
    mktempdir() do dir
        path = joinpath(dir, "rx.yaml")
        function fixture(p1="", p2="")
            write(
                path,
                """
    units: {activation-energy: K}
    phases:
    - name: gas
      thermo: ideal-gas
      species: [H2, H]
    species:
    - name: H2
      composition: {H: 2}
      thermo: {model: NASA7, temperature-ranges: [200, 3000], data: [[3.5,0,0,0,0,0,0]]$p1}
    - name: H
      composition: {H: 1}
      thermo: {model: NASA7, temperature-ranges: [200, 3000], data: [[2.5,0,0,0,0,0,0]]$p2}
    reactions:
    - equation: H2 <=> 2 H
      rate-constant: {A: 2.0, b: 0, Ea: 720}
    """,
            )
        end
        fixture()
        old = load_mechanism(path)
        si = load_mechanism(path; convention=:cantera)
        @test (old.gas_constant, old.reference_pressure) == (8.314, 1e5)
        @test (si.gas_constant, si.reference_pressure) == (R_SI, 101325.0)
        @test si.reactions[1].kinetics.Ea == 720R_SI
        @test old.reactions[1].kinetics.Ea == 720R_GAS
        @test_throws ArgumentError load_mechanism(path; convention=:unknown)
        fixture(", reference-pressure: 1 bar", ", reference-pressure: 100000 Pa")
        bar = load_mechanism(path; convention=:cantera)
        @test bar.reference_pressure == 100000.0
        fixture(", reference-pressure: 1 bar")
        @test_throws ArgumentError load_mechanism(path; convention=:cantera)
        @test_throws ArgumentError Mechanism(;
            species=si.species, reactions=si.reactions, gas_constant=NaN
        )
        @test_throws ArgumentError Mechanism(;
            species=si.species, reactions=si.reactions, reference_pressure=0.0
        )
        kc = KcData(only(si.reactions), si)
        kbar = KcData(only(bar.reactions), bar)
        @test equilibrium_constant(kc, 900.0)/equilibrium_constant(kbar, 900.0) ≈ 1.01325
        @test equilibrium_constant_dT(kc, 900.0) ≈
            ForwardDiff.derivative(t->equilibrium_constant(kc, t), 900.0)
        @test cp_molar(si.species[1].thermo, 900.0; R=si.gas_constant) == 3.5R_SI
        for m in (si, old)
            phase = ChemPhaseSystem(m; config=convenience_config(:fixedT))
            prob = build_problem(phase, Dict("H2"=>1.0, "H"=>0.0), (0.0, 1.0); jac_strategy=:none)
            @test prob.ps[:R_gas] == m.gas_constant
            @test prob.ps[:P_std] == m.reference_pressure
            @test prob.ps[:k_1_theta] ≈ 720.0
            @test prob.u0[state_index(extract_system(phase), "P")] ≈ 300m.gas_constant
        end
        k = PlogRate([ChemMechSim.PlogPoint(1e5, 2.0, 0.0, 720R_SI)])
        @test plog_rate(k, 900.0, 1e5; R=R_SI) ≈ 2exp(-0.8)
        @test plog_dkdT(k, 900.0, 1e5; R=R_SI) ≈ 2exp(-0.8)*720/900^2
        @parameters T P
        for m in (si, old)
            ctx = ChemMechSim.RateCtx(
                m, Dict{Int,Any}(), T, 1, 1.0, nothing, nothing, Dict{Int,Any}(), P, Any[]
            )
            symbolic_kf(k, ctx)
            id = ChemMechSim.PLOG_NEXT_ID[]
            @test ChemMechSim.plog_kf(900.0, 1e5, id) ≈ plog_rate(k, 900.0, 1e5; R=m.gas_constant)
            @test ChemMechSim.plog_kf_dT(900.0, 1e5, id) ≈
                plog_dkdT(k, 900.0, 1e5; R=m.gas_constant)
        end
    end
end
end
