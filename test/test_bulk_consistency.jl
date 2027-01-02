module BulkConsistency
using ChemMechSim, Test, DynamicQuantities

const abc = [SpeciesData(id=i, name=name, elements=Dict("C"=>1))
             for (i,name) in ((17,"A"), (3,"B"), (5,"C"))]
arr(k) = ElementaryArrhenius(k, 0, 0)
kc(k) = EquilibriumReverse(k; basis=:concentration)
function edge(i, j, policy; k=1., left=1., right=1., meta=ReactionMeta())
    ReactionData(reactants=Dict(i=>left), products=Dict(j=>right), kinetics=arr(k),
                 reverse_policy=policy, meta=meta)
end
function triangle(K)
    reactions = [edge(17, 3, ExplicitReverse(arr(1.)); k=2.),
                 edge(3, 5, kc(3.)), edge(17, 5, kc(K))]
    Mechanism(; bulks=[LiquidPhase(:aq; species=abc, reactions)])
end

@testset "B13 direction, temperature and consistency modes" begin
    valid = triangle(6.)
    report = check_thermodynamic_consistency(valid; mode=:error)
    aq = report.phases[:aq]
    @test aq.status === :consistent
    @test aq.temperature == 298.15
    cycle = only(aq.cycles)
    @test cycle.directions == [1 => -1., 2 => -1., 3=>1.]
    @test cycle.actual == 6.
    @test cycle.expected ≈ 6. rtol=1e-12
    @test abs(cycle.log_residual) <= 1e-12
    @test cycle.passed
    bad = triangle(10.)
    result = @test_logs (:warn, r"aq.*cycle.*expected.*actual") check_thermodynamic_consistency(bad)
    @test result.phases[:aq].status === :inconsistent
    failure = only(result.phases[:aq].cycles)
    @test failure.expected ≈ 6. rtol=1e-12
    @test failure.actual == 10.
    @test failure.log_residual ≈ log(10/6) rtol=1e-12
    @test !failure.passed
    @test_throws "cycle" check_thermodynamic_consistency(bad; mode=:error)
    @test check_thermodynamic_consistency(bad; mode=:off).phases[:aq].status === :off
    @test_throws "mode" check_thermodynamic_consistency(valid; mode=:ignore)
    @test_throws "temperature" check_thermodynamic_consistency(valid; temperature=0.)
    dynamic = triangle(T -> T / 50)
    @test check_thermodynamic_consistency(dynamic; temperature=300., mode=:error).temperature == 300.
    @test_throws "cycle" check_thermodynamic_consistency(dynamic; temperature=500., mode=:error)
    for invalid in (0., -1., Inf, NaN)
        @test_throws ArgumentError check_thermodynamic_consistency(triangle(T -> invalid); mode=:off)
    end
end

@testset "B13 independent cycles across different orders with excluded rows" begin
    members = [abc[1], SpeciesData(id=3, name="B", elements=Dict("C"=>2)),
               SpeciesData(id=5, name="C", elements=Dict("C"=>2))]
    rows = [edge(17, 3, kc(2u"m^3/mol"); left=2.),
            edge(3, 5, Irreversible()),
            edge(3, 5, kc(3.)),
            edge(5, 17, kc(1/36); left=2., right=4.),
            edge(17, 5, EquilibriumReverse(6000.; basis=:activity); left=2.),
            edge(3, 5, ExplicitReverse(arr(1.)); meta=ReactionMeta(orders=Dict(3=>2.)))]
    aq = LiquidPhase(:aq; species=members, reactions=rows, standard_concentration=1000.)
    gas = Mechanism(; species=abc, reactions=[edge(3, 5, kc(4.))], bulks=[aq])
    report = check_thermodynamic_consistency(gas; mode=:error)
    @test report.phases[:gas].status === :no_cycle
    checked = report.phases[:aq]
    @test checked.status === :partial
    @test length(checked.cycles) == 2
    first_cycle, second_cycle = checked.cycles
    @test first_cycle.directions == [1=>2., 3=>2., 4=>1.]
    @test first_cycle.expected ≈ 1/36 rtol=1e-12
    @test second_cycle.directions == [1 => -1., 3 => -1., 5=>1.]
    @test second_cycle.actual ≈ 6. rtol=1e-12
    @test all(c -> c.passed, checked.cycles)
    @test any(s -> s.reaction == 2 && s.reason === :irreversible, checked.skipped)
    @test any(s -> s.reaction == 6 && s.reason === :incompatible_orders, checked.skipped)
    rows[5] = edge(17, 5, kc(10.); left=2.)
    wrong = LiquidPhase(:aq; species=members, reactions=rows)
    @test_throws "cycle" check_thermodynamic_consistency(Mechanism(; bulks=[wrong]); mode=:error)
end

@testset "B13 independent comparison with known standard Gibbs energies" begin
    equal = ConstantCp(298.15, 0., 0., 0., 200., 1000., R_GAS)
    members = [SpeciesData(id=s.id, name=s.name, thermo=equal) for s in abc]
    for reverse in (ExplicitReverse(arr(0.5)), kc(2.))
        aq = LiquidPhase(:aq; species=members, reactions=[edge(17,3,reverse)],
                         standard_concentration=1000.)
        m = Mechanism(; bulks=[aq])
        report = @test_logs (:warn, r"aq.*standard state") check_thermodynamic_consistency(m)
        comparison = only(report.phases[:aq].comparisons)
        @test comparison.reaction == 1
        @test comparison.actual ≈ 2. rtol=1e-12
        @test comparison.expected ≈ 1. rtol=1e-12
        @test !comparison.passed
        @test_throws "standard state" check_thermodynamic_consistency(m; mode=:error)
        @test isempty(check_thermodynamic_consistency(m; mode=:off).phases[:aq].comparisons)
    end
end

@testset "B13 checks only the available rate dependencies" begin
    handlers = Dict(:linear => p -> (dependencies=(:P,), unit=u"s^-1",
        basis=:concentration, derivatives=:symbolic, evaluate=P -> P/p))
    rate = BulkRate(:linear, 1e5; rate_type_handlers=handlers)
    rows = [edge(17, 3, ExplicitReverse(rate); k=2.), edge(3, 5, kc(3.)), edge(17, 5, kc(6.))]
    m = Mechanism(; bulks=[LiquidPhase(:aq; species=abc, reactions=rows)])
    at_one_bar = check_thermodynamic_consistency(m; pressure=1e5u"Pa", mode=:error)
    @test at_one_bar.phases[:aq].pressure == 1e5
    @test only(at_one_bar.phases[:aq].cycles).passed
    @test_throws "cycle" check_thermodynamic_consistency(m; pressure=2e5, mode=:error)
    unknown = check_thermodynamic_consistency(m; mode=:error).phases[:aq]
    @test unknown.status === :no_cycle
    @test any(s -> s.reaction == 1 && s.reason === :state_dependent_rates, unknown.skipped)
end

@testset "B13 checks kinetic ratios after per-instance overrides" begin
    m = triangle(6.)
    bulks = [(id=id, phase=:aq, volume=1e-3, amounts=(A=1e-3,)) for id in (:fine, :coarse)]
    r = BatchReactor(m; bulks, consistency=:error)
    span = (0., 1.)
    local_rate = BulkRate(:state, nothing; rate_type_handlers=Dict(:state => _ -> (
        dependencies=(17,), unit=u"s^-1", basis=:concentration, derivatives=:symbolic, evaluate=c -> c)))
    rows = [edge(17,3,ExplicitReverse(local_rate); k=2.),edge(3,5,kc(3.)),edge(17,5,kc(6.))]
    network = Mechanism(; bulks=[LiquidPhase(:aq; species=abc, reactions=rows)])
    installed = BatchReactor(network; bulks, consistency=:error)
    results = check_thermodynamic_consistency(installed; temperature=298.15)
    @test results.instances[:fine].concentrations[17] ≈ 1. rtol=1e-12
    @test results.instances[:coarse].status === :consistent
    @test_throws "coarse" build_problem(installed,span; temperature=298.15,
        initials=(coarse=(amounts=(A=2e-3,),),))
    @test_throws "coarse" check_thermodynamic_consistency(r; temperature=298.15, params=[(:coarse,1)=>4.])
    @test_throws "coarse" build_problem(r, span; temperature=298.15, params=[(:coarse,1)=>4.])
    @test length(build_problem(r, span; temperature=298.15).u0) == 6
    @test check_thermodynamic_consistency(m; mode=:error).phases[:aq].status === :consistent
end
end
