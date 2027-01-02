using Test
using ChemMechSim
using ChemMechSim: SpeciesData, SpeciesID, ReactionData, Mechanism, ElementaryArrhenius,
                   LindemannFalloff, load_mechanism, validate, BatchReactor, ChemPhaseSystem,
                   extract_system, simulate, convenience_config,
                   u_molar
using ModelingToolkit: ModelingToolkit, unknowns, equations
using OrdinaryDiffEq: ODEFunction, FBDF, ReturnCode
using SparseArrays: nnz

# —— Phase 5b Task 1: characterize the two probe-unblocker fixes ———————————————

@testset "Phase 5b: CH2(S) labelled-state name parses (parens allowed)" begin
    # Regression: species names with parens (GRI30's singlet methylene CH2(S))
    # must tokenize. Before the fix, _parse_terms rejected them (regex [A-Za-z0-9]*).
    r = ChemMechSim._parse_equation("O + CH2(S) <=> H2 + CO")
    @test r.reactants == Dict("O" => 1.0, "CH2(S)" => 1.0)
    @test r.products  == Dict("H2" => 1.0, "CO" => 1.0)
    @test r.reversible
    @test !r.third_body
    # coefficient form + irreversible arrow
    r2 = ChemMechSim._parse_equation("2 CH2(S) => CH2")
    @test r2.reactants == Dict("CH2(S)" => 2.0)
    @test r2.products  == Dict("CH2" => 1.0)
    @test !r2.reversible
end

@testset "Phase 5b: LindemannFalloff lowers + matches analytic rate (F≡1)" begin
    # Regression: before the fix, LindemannFalloff had no _direct_kf method and crashed
    # at lowering ("_direct_kf: not implemented for LindemannFalloff"). GRI30 has 3 such
    # reactions (#12 O+CO(+M)<=>CO2(+M), #185 N2O(+M)<=>N2+O(+M), #237 H+HCN(+M)<=>H2CN(+M)).
    # A + B (+M) <=> C (+M), k0=1e6 (low), kinf=1e3 (high); every species third-body α=1.
    sp = [SpeciesData(id=SpeciesID(1), name="A"),
          SpeciesData(id=SpeciesID(2), name="B"),
          SpeciesData(id=SpeciesID(3), name="C")]
    eff = Dict(SpeciesID(1) => 1.0, SpeciesID(2) => 1.0, SpeciesID(3) => 1.0)
    kin = LindemannFalloff(ElementaryArrhenius(1.0e6, 0.0, 0.0),   # k0 (low)
                           ElementaryArrhenius(1.0e3, 0.0, 0.0),   # kinf (high)
                           eff)
    rxn = ReactionData(reactants=Dict(SpeciesID(1) => 1.0, SpeciesID(2) => 1.0),
                       products =Dict(SpeciesID(3) => 1.0), kinetics=kin)
    mech = Mechanism(species=sp, reactions=[rxn])
    phase = ChemPhaseSystem(mech); sys = extract_system(phase)
    @test length(unknowns(sys)) == 3                       # lowered without crashing
    idx = _state_index(sys)
    # Hand-written Lindemann RHS (F≡1): rate = kinf·(Pr/(1+Pr))·[A]·[B], Pr = k0·[M]/kinf
    function lind_rhs!(dc, c)
        A, B, C = c; Meff = A + B + C
        k0, kinf = 1.0e6, 1.0e3
        Pr = k0 * Meff / kinf
        rate = kinf * (Pr / (1 + Pr)) * A * B
        dc[1] = -rate; dc[2] = -rate; dc[3] = rate
        return dc
    end
    c = [0.7, 0.5, 0.3]                                    # id-ordered [A,B,C]
    u = zeros(3); for (i, n) in enumerate(("A", "B", "C")); u[idx[n]] = c[i]; end
    du = zeros(3); ODEFunction(sys)(du, u, _pvals(sys), 0.0)
    dc = lind_rhs!(zeros(3), c)
    for (i, n) in enumerate(("A", "B", "C"))
        @test du[idx[n]] ≈ dc[i]  rtol = 1e-7             # CS-order du vs id-order dc, by name
    end
end

let mech = load_mechanism(_GRI30_YAML)
    @testset "Phase 5b: GRI30 load + validate + structure" begin
        @test length(mech.species) == 53
        @test length(mech.reactions) == 325
        counts = Dict{DataType,Int}()
        for r in mech.reactions
            counts[typeof(r.kinetics)] = get(counts, typeof(r.kinetics), 0) + 1
        end
        @test counts[ElementaryArrhenius]  == 284
        @test counts[ThirdBodyArrhenius]   == 12
        @test counts[TroeFalloff]          == 26
        @test counts[LindemannFalloff]     == 3
        @test count(r -> r.meta.duplicate, mech.reactions) == 6
        # T_range trimmed to [300,3000] to avoid the over-conservative low-end NASA warnings.
        rep = validate(mech; config=convenience_config(:adiabatic_constV), T_range=(300.0, 3000.0))
        @test isempty(rep.errors)
        @info "GRI30 validate" n_errors=length(rep.errors) n_warnings=length(rep.warnings)
    end

    reactor = BatchReactor(mech; mode=:adiabatic_constV)
    sys = extract_system(reactor)
    @testset "Phase 5b: GRI30 lowers + compiles + dense Jacobian builds" begin
        @test length(unknowns(sys)) == 55  # 53 concentrations, T and P
        @test length(equations(sys)) == 55
        jac = ModelingToolkit.calculate_jacobian(sys; sparse=false)
        @test size(jac) == (55, 55)
        code = ChemMechSim._jacobian_code(sys, jac)
        # Check the function directly without rendering the full Jacobian.
        @test code isa Expr && Meta.isexpr(code, :function, 2)
    end

    @testset "Phase 5b: GRI30 CH4-air const-V ignition (FBDF, U conserved)" begin
        T0 = 1500.0
        c_tot = 101325.0 / (8.314 * T0)
        X0 = Dict("CH4" => 1.0/10.52, "O2" => 2.0/10.52, "N2" => 7.52/10.52)
        u0 = Dict(sp.name => get(X0, sp.name, 0.0) * c_tot for sp in mech.species)
        u0["T"] = T0
        sol = simulate(reactor, (0.0, 5.0e-3); u0=u0, solver=FBDF(), reltol=1e-8, abstol=1e-12)
        @test sol.retcode == ReturnCode.Success
        T_end = Float64(sol(5.0e-3; idxs=_var(sys, "T")))
        @test T_end > 2500.0
        ts = range(0.0, 5.0e-3; length=2001)
        Ts = [Float64(sol(t; idxs=_var(sys, "T"))) for t in ts]
        dTdt = diff(Ts) ./ diff(ts)
        t_ign = ts[argmax(abs.(dTdt)) + 1]
        @test 0.5e-3 < t_ign < 5.0e-3
        # adiabatic const-V invariant: U = Σ cᵢ·ūᵢ(T) conserved (relative drift).
        function U_at(t)
            Tv = Float64(sol(t; idxs=_var(sys, "T")))
            u = 0.0
            for sp in mech.species
                u += Float64(sol(t; idxs=_var(sys, sp.name))) * u_molar(sp.thermo, Tv)
            end
            return u
        end
        U0 = U_at(0.0); U1 = U_at(5.0e-3)
        @test abs(U1 - U0) / abs(U0) < 1.0e-4
        @info "GRI30 CH4-air ignition" T_end=T_end t_ignition_ms=round(t_ign*1e3, digits=3) U_drift_rel=abs(U1-U0)/abs(U0)
    end

    @testset "Phase 5b: GRI30 Jacobian is dense (sparse codegen pathological — known issue)" begin
        jac_sp = ModelingToolkit.calculate_jacobian(sys; sparse=true)
        n = length(unknowns(sys))
        density = nnz(jac_sp) / n^2
        @test density > 0.5
        @info "GRI30 Jacobian density" n=n nnz=nnz(jac_sp) density_pct=round(density*100, digits=1)
    end
end
