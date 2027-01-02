module BulkHandlers
using ChemMechSim, Test, DynamicQuantities

const sides = (reactants=Dict(42=>1.), products=Dict(7=>1.))
const simple = ElementaryArrhenius(0.03,0,0)
const direct = EquilibriumReverse(3.; basis=:concentration)
const law = (dependencies=(:T,7), unit=u"s^-1", basis=:concentration, derivatives=:symbolic,
             evaluate=(T,cB) -> T*1e-4/(1+cB))
const thermo = (dependencies=(:T,), unit=u"J/mol", basis=:standard, derivatives=:symbolic)
potential(K) = BulkThermo(:g,K; thermo_type_handlers=Dict(:g=>k -> merge(thermo,
    (evaluate=T -> -R_GAS*T*log(k),))))
registered(h) = BulkRate(:inhibited,nothing; rate_type_handlers=Dict(:inhibited=>p -> h))

function local_model(kin)
    a = SpeciesData(id=42,name="A",thermo=potential(1.))
    b = SpeciesData(id=7,name="B",thermo=potential(3.))
    rx = BulkReaction(; sides..., kinetics=kin, reversible=true)
    aq = LiquidPhase(:aq; species=[a,b],reactions=[rx],standard_concentration=1000.)
    return Mechanism(;bulks=[aq])
end

@testset "Registered models use the same local SI variables in MTK and bulk_rates" begin
    m = local_model(registered(law))
    @test gibbs(m,:B,300.) ≈ -R_GAS*300log(3.) rtol=1e-12
    @test_throws "Gibbs" enthalpy(m,:B,300.)
    bad = local_model(registered(merge(law,(evaluate=(T,cB) -> -1.,))))
    gas_bad = Mechanism(;species=species(bad),reactions=reactions(bad))
    @test_throws "rate" gas_rates(gas_bad,[1.,0.],300.)
    @test_throws "rate" build_problem(BatchReactor(gas_bad),Dict(:A=>1.,:B=>0.),(0.,1.))
    @test_throws "rate" build_problem(BatchReactor(bad),(0.,1.);temperature=300.,amounts=(A=1.,))
    r = BatchReactor(m;volume=0.002)
    for (T,cB) in ((270.,0.),(350.,1.))
        rates = only(bulk_rates(m,[2.,cB],T))
        expected = T*1e-4/(1+cB)*(2-cB/3)
        @test rates.net ≈ expected rtol=1e-12
        @test rates.Kc ≈ 3. rtol=1e-12
        prob = build_problem(r,(0.,1.); temperature=T, concentrations=(A=2.,B=cB))
        du = similar(prob.u0)
        prob.f(du,prob.u0,prob.p,0.)
        @test du[state_index(r,:A)] ≈ -0.002expected rtol=1e-12
    end
    @test_throws "handler" BulkRate(:missing,1.; rate_type_handlers=Dict())
    @test_throws "dependencies" registered((unit=u"s^-1",))
    @test_throws "derivatives" registered(merge(law,(derivatives=:none,)))
    @test_throws "basis" registered(merge(law,(basis=:volume,)))
    @test_throws "unit" BatchReactor(local_model(registered(merge(law,(unit=u"m",)))))
    @test_throws "dependency" BatchReactor(local_model(registered(merge(law,(dependencies=(:T,1),)))))
    @test_throws "pressure" BatchReactor(local_model(registered(merge(law,(dependencies=(:T,:P),)))))
end

@testset "Reverse strategies and gas equilibrium" begin
    @test_throws "reverse" BulkReaction(sides.reactants,sides.products,simple,Irreversible(),
                                          ReactionMeta(reverse_orders=Dict(7=>2.)))
    @test_throws "reverse" BulkReaction(;sides..., kinetics=simple, reversible=false, reverse_rate=simple)
    @test_throws "reverse" BulkReaction(;sides..., kinetics=simple, reversible=false, equilibrium_constant=direct)
    @test_throws "reverse" BulkReaction(;sides..., kinetics=simple, reverse_rate=simple, equilibrium_constant=direct)
    a = SpeciesData(id=42,name="A", elements=Dict("C"=>1,"E"=>-1))
    b = SpeciesData(id=7,name="B", elements=Dict("C"=>1))
    rx = BulkReaction(; sides..., kinetics=simple, equilibrium_constant=direct)
    unbalanced = Mechanism(; species=[a,b], reactions=[rx], elements=["C","E"])
    @test !isempty(validate(unbalanced).errors)
    m = Mechanism(; species=[SpeciesData(id=42,name="A",elements=Dict("C"=>1)),b], reactions=[rx])
    wrong = BulkReaction(; sides..., kinetics=simple,
                         reverse_policy=EquilibriumReverse(T -> T-310.;basis=:concentration))
    old = BatchReactor(Mechanism(; species=m.species,reactions=[wrong]); consistency=:off)
    @test_throws "equilibrium" build_problem(old,Dict(:A=>1.,:B=>0.),(0.,1.))
    aq = local_model(registered(law))
    custom = Mechanism(;species=species(aq),reactions=reactions(aq))
    @test only(gas_rates(custom,[2.,1.],300.)).net ≈ 0.025 rtol=1e-12
    @test_throws "pressure" bulk_rates(custom,[2.,1.],300.;pressure=1e5)
    @test only(bulk_rates(custom,[2.,1.],300.;pressure=900R_GAS)).net ≈ 0.025 rtol=1e-12
    gas = BatchReactor(custom;volume=0.002)
    problem = build_problem(gas,Dict(:A=>2.,:B=>1.),(0.,1.))
    rhs = similar(problem.u0)
    problem.f(rhs,problem.u0,problem.p,0.)
    @test rhs[state_index(gas,:A)] ≈ -0.002*0.025 rtol=1e-12
    @test only(gas_rates(m,[0.,1.],300.)).kr ≈ 0.01 rtol=1e-12
    r = BatchReactor(m;gas=(phase=:gas, volume=0.001))
    p = build_problem(r,(0.,1.);temperature=300., concentrations=(B=1.,))
    du = similar(p.u0)
    p.f(du,p.u0,p.p,0.)
    @test du[state_index(r,:A)] ≈ 1e-5 rtol=1e-12
end
end
