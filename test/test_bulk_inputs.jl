module BulkInputs
using ChemMechSim, Test, OrdinaryDiffEq, DynamicQuantities
import ModelingToolkit as MTK

const a = SpeciesData(id=42, name="A", molecular_weight=0.012)
const b = SpeciesData(id=5, name="B", molecular_weight=0.024)
const aq = LiquidPhase(:aq; species=[a,b],
    state=(temperature=298.15, concentrations=Dict(:A=>2., :B=>3.)))
const m = Mechanism(; bulks=[aq])
const span = (0., 1.)

@testset "Shared input path and fixed volumes" begin
    r = BatchReactor(m; volume=2e-3u"m^3", reference_volume=0.5)
    u = initial_state(r)
    @test u[:aq,:A] == 0.004
    @test u[:aq,"B"] == 0.006
    @test !state_layout(r).normalized
    @test state_layout(BatchReactor(m)).normalized
    @test state_layout(BatchReactor(m; bulks=[(phase=:aq,volume_ratio=0.1)])).normalized
    i = state_index(r, :A)
    j = state_index(r, "B")
    p = build_problem(r,u,span)
    @test p.u0[i] == 0.004 && p.u0[j] == 0.006
    @test p.kwargs[:reltol] == 1e-8
    @test p.kwargs[:abstol] == 1e-12 * 0.002
    @test build_problem(r,span; inventories=Dict(:A=>0.008,:B=>0.012)).u0 == p.u0
    @test build_problem(r,span; amounts=Dict(:A=>0.004u"mol",:B=>0.006u"mol")).u0 == p.u0
    @test build_problem(r,span; mole_fractions=(A=2.,B=3.),total_amount=0.01).u0 ≈ p.u0
    @test build_problem(r,span; mass_fractions=(A=1.,B=3.),total_concentration=5.).u0 ≈ p.u0
    @test initial_state(r; amounts=Dict(:A=>1.))[:aq,:B] == 0
    s = simulate(r,span; u0=u)
    @test s.retcode == ReturnCode.Success
    @test volume(s; t=0.5) == 2e-3
    @test concentration(s,:B; t=0.5) ≈ 3.
    @test inventory(s,:A; t=0.5) ≈ 0.008
    @test mole_fraction(s,:A; t=0.5) ≈ 0.4
    @test mass_fraction(s,:A; t=0.5) ≈ 0.25
    @test_throws ArgumentError coverage(s,:A)
    @test_throws ArgumentError volume(s; instance=:missing)
    @test_throws ArgumentError build_problem(r,u,span; amounts=Dict())
end

@testset "Instance overrides, inheritance and selectors" begin
    first = (id=:fine,phase=:aq,volume_ratio=0.25)
    second = (id=:coarse,phase=:aq,volume=0.25,amounts=Dict(:B=>2.))
    r = BatchReactor(m; reference_volume=2., bulks=[first,second])
    u = initial_state(r)
    @test u[:fine,:A] == 1. && u[:fine,:B] == 1.5
    @test u[:coarse,:A] == 0. && u[:coarse,:B] == 2.
    over = (fine=(inventories=Dict(:B=>0.1),), coarse=(amounts=Dict(),))
    p = build_problem(r,span; initials=over)
    @test p.u0[state_index(r,:B;instance=:fine)] == 0.2
    @test count(!iszero, p.u0) == 1
    @test initial_state(r).amounts == u.amounts
    @test_throws ArgumentError initial_state(r; amounts=Dict(:A=>1))
    @test_throws ArgumentError initial_state(r; initials=(missing=(amounts=Dict(),),))
    @test_throws ArgumentError state_index(r,:A; phase=:aq)
    @test_throws ArgumentError state_index(r,:B; instance=:missing)
    for slot in state_layout(r).slots
        @test slot.unit === :mol
        @test isequal(slot.variable, MTK.unknowns(extract_system(r))[slot.index])
        @test MTK.getmetadata(slot.variable, MTK.VariableUnit, nothing) == ChemMechSim.ChemUnits.mol
    end
    tol = (default=1e-6, phase=Dict(:aq=>1e-7), species=Dict((:aq,:coarse,:A)=>1e-9))
    at = solver_abstol(r,tol)
    @test at[state_index(r,"A";instance=:coarse)] == 0.25e-9
    @test at[state_index(r,"A";instance=:fine)] == 0.5e-7
    @test solver_abstol(r,at;basis=:mol) == at
    s = simulate(r,span; initials=over)
    @test amount(s,:B;instance=:fine,t=0.) == 0.2
    @test mass_fraction(s,:B;instance=:fine,t=0.) == 1.
    @test_throws ArgumentError amount(s,:B)
    @test_throws ArgumentError mole_fraction(s,:A;instance=:coarse)
    @test_throws ArgumentError concentration(s,:A;phase=:aq)
    @test_throws ArgumentError volume(s;phase=:aq)
end

@testset "Gas initialization and explicit selection" begin
    mixed = Mechanism(; species=[a,b], reactions=ReactionData[], gas_id=:g, bulks=[aq])
    gas = (id=:air, phase=:g, volume=0.002, mole_fractions=(A=1.,B=3.), pressure=1e5)
    r = BatchReactor(mixed; gas, bulks=[(phase=:aq,volume=0.001)])
    u = initial_state(r; temperature=350.)
    @test u[:air,:A] ≈ 0.25 * 1e5 * 0.002 / (350 * mixed.gas_constant)
    s = simulate(r,span; u0=u)
    @test s[extract_system(r).P] ≈ fill(1e5, length(s.t)) rtol=1e-12
    @test mass_fraction(s,:A; instance=:air,t=0.) ≈ 1/7
    @test mass_fraction(s,:A; instance=:aq,t=0.) ≈ 0.25
    @test_throws ArgumentError state_index(r,"A")
    @test_throws ArgumentError initial_state(r; initials=(air=(amounts=(A=2.,),),))
    u.amounts[:air,"A"] = u.amounts[:air,"B"] = 0.
    @test_throws "air" build_problem(r,u,span)
    @test isempty(state_layout(BatchReactor(mixed; gas=nothing)).gas)
    @test length(state_layout(BatchReactor(mixed; bulks=[])).slots) == 2
    loaded = Mechanism(load_mechanism(joinpath(@__DIR__, "..", "examples", "mechanism",
                                                "interfaces", "ozone.yaml")); bulks=[aq])
    @test_throws ArgumentError BatchReactor(loaded; gas=nothing)
    @test isempty(state_layout(BatchReactor(loaded; surfaces=[], gas=nothing)).gas)
end

@testset "Invalid bulk geometry, composition and models" begin
    for bad in (0., -1., NaN, Inf)
        @test_throws ArgumentError BatchReactor(m; volume=bad)
        @test_throws ArgumentError BatchReactor(m; reference_volume=bad)
        @test_throws ArgumentError BatchReactor(m; bulks=[(phase=:aq, volume_ratio=bad)])
    end
    @test_throws ArgumentError BatchReactor(m; mode=:adiabatic_constV)
    @test_throws ArgumentError BatchReactor(m; constraint=:constant_pressure)
    @test_throws ArgumentError BatchReactor(m; eos=:ideal_gas)
    @test_throws ArgumentError BatchReactor(m; bulks=[])
    @test_throws ArgumentError BatchReactor(m; bulks=[(phase=:aq, volume=1.,volume_ratio=0.1)])
    @test_throws "right" BatchReactor(m; bulks=[(phase=:aq,id=:left,volume=1.),(phase=:aq,id=:right)])
    @test_throws "duplicate" BatchReactor(m; bulks=fill((phase=:aq,id=:x,volume=1.),2))
    r = BatchReactor(m)
    for bad in (0., -1., NaN, Inf)
        @test_throws ArgumentError initial_state(r; temperature=bad)
    end
    for bad in (-1., Inf, NaN)
        @test_throws "aq" initial_state(r; amounts=Dict(:A=>bad))
    end
    @test_throws "aq" initial_state(r; amounts=(C=2.,))
    @test_throws "aq" initial_state(r; concentrations=Dict(),amounts=Dict())
    @test_throws "aq" initial_state(r; total_amount=-1.)
    @test_throws "aq" initial_state(r; mole_fractions=(A=1.,))
    @test_throws "aq" initial_state(r; mass_fractions=(A=0.,),total_amount=1.)
    @test_throws ArgumentError build_problem(r,span; params=[(:aq,1)=>1.])
    c = SpeciesData(id=1, name="C")
    s = BatchReactor(Mechanism(; bulks=[SolidPhase(:solid; species=[c])]))
    @test_throws "temperature" initial_state(s; amounts=Dict())
    @test_throws "solid" build_problem(s,span; temperature=300.)
    @test_throws "molecular weight" initial_state(s; temperature=300.,mass_fractions=(C=1.,),total_amount=1.)
    rx = ReactionData(reactants=Dict(42=>2.), products=Dict(5=>1.),
                      kinetics=ElementaryArrhenius(1,0,0), reverse_policy=ThermoReverse())
    bad = LiquidPhase(:bad; species=[a,b], reactions=[rx])
    @test_throws "reverse" BatchReactor(Mechanism(; bulks=[bad]))
end

@testset "Temperature-dependent rate and raw name isolation" begin
    occupied = SpeciesData(id=5, name="n_bulk_1_1")
    network = [a, occupied, SpeciesData(id=11, name="V")]
    rx = ReactionData(reactants=Dict(42=>1.), products=Dict(5=>1.),
                      kinetics=ElementaryArrhenius(1e-4, 1., 0.))
    phase = GenericBulkPhase(:other; species=network, reactions=[rx])
    r = BatchReactor(Mechanism(; bulks=[phase]); volume=0.01)
    sys = extract_system(r)
    for (i,v) in enumerate(MTK.unknowns(sys))
        @test state_index(r, MTK.getname(v)) == i
    end
    for T in (275., 350.)
        p = build_problem(r,span; temperature=T, concentrations=(A=1.,))
        du = similar(p.u0)
        p.f(du,p.u0,p.p,0.)
        @test du[state_index(r,:A)] ≈ -1e-4 * T * 0.01 rtol=1e-12
        @test du[state_index(r,:n_bulk_1_1)] ≈ 1e-4 * T * 0.01 rtol=1e-12
        @test du[state_index(r,:V)] == 0
    end
    @test_throws "other" initial_state(r; temperature=300., amounts=(A=1.0u"m^3",))
    @test_throws "other" initial_state(r; temperature=300., amounts="A")
end
end
