module M7Reactor
using ChemMechSim, ChemMechSim.Interfaces, Test

const mechanisms = joinpath(@__DIR__, "..", "..", "examples", "mechanism")
const ozone = joinpath(mechanisms, "interfaces", "ozone.yaml")

function rhs(prob)
    du = similar(prob.u0)
    prob.f(du,prob.u0,prob.p,0.)
    du
end

@testset "Gas mass fractions on a selected phase" begin
    m = load_mechanism(joinpath(mechanisms, "interfaces", "thermo.yaml"); phase="gas")
    r = BatchReactor(m)
    @test initial_state(r;Y=Dict(:He=>0.5,:H2=>0.5))["He"] ≈ 8.632844866375553 rtol=1e-12
end

@testset "C15 shared gas and independent site pools" begin
    m = load_mechanism(ozone)
    original = deepcopy(m.surfaces["carbon"].state)
    function experiment(a,x)
        surfaces = [(phase="carbon",id=:fine,area_per_volume=a),
                    (phase="carbon",id=:coarse,area_per_volume=2.)]
        r = BatchReactor(m;surfaces,checks=true)
        coverages = Dict(:fine=>Dict("V"=>1-x,"O3X"=>x),:coarse=>Dict("V"=>0.7,"OX"=>0.3))
        p = build_problem(r,(0.,1.);coverages)
        @test length(p.u0) == 2+2*3
        @test surface_coverages(r,:fine,p.u0) ≈ [1-x,x,0.]
        @test surface_coverages(r,:coarse,p.u0) ≈ [0.7,0.,0.3]
        i = state_index(extract_system(r),"O3")
        A = Gas(r.phase.air,:O3)
        flux(id) = diagnostics(r,p.u0,0.;temperature=300.,instance_id=id,gas=A).net
        @test rhs(p)[i] ≈ -2*0.05*p.u0[i]^2 - flux(:fine) - flux(:coarse) rtol=1e-12
        init = initial_state(r;coverages)
        fixed = Dict(s.species=>p.u0[s.index] for s in state_layout(r).slots if s.instance === :coarse)
        @test length(fixed) == 3
        return (; fixed, rate=flux(:coarse), changed=flux(:fine), init)
    end
    a,b = experiment(4.,0.25),experiment(8.,0.4)
    @test a.fixed == b.fixed && a.rate == b.rate && a.changed != b.changed
    @test experiment(4.,0.25) == a
    @test m.surfaces["carbon"].state == original
end

@testset "C16 area and volume bases for a site-free transfer" begin
    sp = SpeciesData(id=3,name="X",elements=Dict("H"=>1),molecular_weight=0.001)
    air = GasPhase(:gas,Mechanism(species=[sp],reactions=ReactionData[]))
    x = Gas(air,:X)
    y = Inventory(:stored,composition_of=x)
    function transfer(law;geometry...)
        rx = InterfaceReaction(:transfer,[x=>1],[y=>1],law)
        int = Interface(:capture,adjacent=(air,),reactions=[rx])
        instance = InterfaceInstance(:dust,int;geometry...)
        model = couple(air,[instance];checks=true)
        p = build_problem(model,initial_state(model,Dict("X"=>2.)),(0.,1.);temperature=300.)
        diag = diagnostics(model,p.u0,0.;instance_id=:dust,temperature=300.,gas=x)
        @test ismissing(diag.site_residual) && isempty(diag.coverages)
        step = only(diag.steps)
        du = rhs(p)
        @test length(du) == 2 && iszero(sum(du))
        @test du[state_index(model,:dust,y)] ≈ step.R rtol=1e-12
        @test du[state_index(extract_system(model),"X")] ≈ -step.R rtol=1e-12
        step
    end
    radius,number_density = 5e-8,1e10
    a = 4π*radius^2*number_density
    for law in (Uptake(x,Velocity(0.2)),VolumeRate(0.05))
        sphere = transfer(law;radius,number_density)
        wall = transfer(law;area_per_volume=a)
        double = transfer(law;area_per_volume=2a)
        @test (sphere.radius,sphere.number_density) == (radius,number_density)
        @test isnothing(wall.radius) && isnothing(wall.number_density)
        @test sphere.R ≈ wall.R rtol=1e-12
        if law isa VolumeRate
            @test wall.basis === :volume && wall.factor == 1 && wall.R == double.R == 0.05
        else
            @test wall.basis === :area && wall.factor == a && wall.R ≈ 0.4a
            @test double.R ≈ 2wall.R
        end
    end
end

@testset "CT7 gas selection at a prescribed temperature" begin
    mktempdir() do dir
        file = joinpath(dir,"gas-temperature.yaml")
        write(file,replace(read(ozone,String),"A: 0.05, b: 0"=>"A: 0.05, b: 0.3"))
        r = BatchReactor(load_mechanism(file);surfaces=[])
        selected = BatchReactor(load_mechanism(file;phase="gas"))
        i = state_index(extract_system(r),"O3")
        span = (0.,1e-6)
        for T in (240.,400.,900.)
            u = initial_state(r;temperature=T,Y=Dict("O3"=>3,"O2"=>2))
            p = build_problem(r,u,span)
            inputs = (; temperature=T, X="O3:1,O2:1")
            @test p.ps[:T] == T
            @test rhs(p)[i] ≈ -2*0.05*T^0.3*(101325/(2R_SI*T))^2
            @test rhs(p) == rhs(build_problem(selected,span;inputs...))
            @test last(simulate(r,span;u0=u).u) == last(simulate(selected,span;inputs...).u)
        end
    end
end

@testset "CT5 missing initial data and CT7 explicit selection" begin
    m = load_mechanism(joinpath(mechanisms, "example_data", "ammonia-Ru-Ba-YSZ-CSM-2019.yaml");phase="Ru_surface")
    r = BatchReactor(m;surfaces=[(phase="Ru_surface",area_per_volume=100.)])
    err = try initial_state(r) catch e; sprint(showerror,e) end
    @test occursin("X or Y",err) && occursin("coverages[Ru_surface]",err)
    @test_throws ArgumentError initial_state(r;X=Dict("H2"=>1.))
    m = load_mechanism(ozone)
    @test_throws ArgumentError lower_to_mtk(m)
    @test_throws ArgumentError ChemPhaseSystem(m)
    @test_throws ArgumentError BatchReactor(m)
    install = (phase="carbon",area_per_volume=4.)
    @test_throws ArgumentError BatchReactor(m;surfaces=[install,install])
    @test_throws ArgumentError BatchReactor(m;surfaces=[install],site_balance=:eliminate)
    @test_throws ArgumentError BatchReactor(m;surfaces=[install],mode=:fixedT)
    @test_throws ArgumentError BatchReactor(m;surfaces=[merge(install,(radius=1.,number_density=1.))])
    gas = BatchReactor(m;surfaces=[])
    selected = BatchReactor(load_mechanism(ozone;phase="gas"))
    @test_throws ArgumentError simulate(gas;coverages=Dict(:carbon=>Dict(:V=>1.)))
    @test_throws ArgumentError build_problem(gas,(0.,1.);temperature=400.,params=[:T=>750.])
    p = build_problem(gas,(0.,1.))
    @test rhs(build_problem(gas,initial_state(gas),(0.,1.))) == rhs(p)
    @test length(p.u0) == 2
    @test rhs(p) == rhs(build_problem(selected,(0.,1.)))
    @test last(simulate(gas,(0.,1.)).u) == last(simulate(selected,(0.,1.)).u)
    r = BatchReactor(m;surfaces=[install])
    p = build_problem(r,(0.,1.))
    @test length(p.u0) == 5
    @test surface_coverages(r,:carbon,p.u0) == [1,0,0]
    @test surface_rates(r,:carbon,p.u0;temperature=300.)[4].forward == 0
    @test initial_state(r)["O3"] ≈ 1e-5*101325/(300R_SI)
    u = initial_state(r;temperature=410.,pressure=2e5,Y=Dict(:O3=>3,:O2=>2))
    @test u["O3"] ≈ u["O2"] ≈ 1e5/(410R_SI)
    @test initial_state(r;temperature=410.,pressure=2e5,X="O3:1, O2:1") == u
    @test_throws ArgumentError initial_state(r;u0=Dict("BAD"=>-1.))
    @test rhs(build_problem(r,u,(0.,1.))) ≈ rhs(build_problem(r,(0.,1.);temperature=410.,
        pressure=2e5,X="O3:1, O2:1"))
    ad = BatchReactor(m;surfaces=[install],energy=:adiabatic)
    init = initial_state(ad;temperature=400.)
    iT = state_index(extract_system(ad),"T")
    @test build_problem(ad,init,(0.,1.)).u0[iT] == 400.
    @test build_problem(ad,(0.,1.);u0=copy(init),temperature=425.).u0[iT] == 425.
    @test first(simulate(ad,(0.,1e-6);u0=init).u)[iT] == 400.
    @test_throws ArgumentError initial_state(r;Y=Dict(:O3=>1),X=Dict(:O2=>1))
    @test_throws ArgumentError initial_state(r;concentrations=Dict(:O3=>1,:O2=>2),pressure=2e5)
    @test_throws ArgumentError initial_state(r;coverages=Dict(:carbon=>Dict(:V=>0.2)))
    @test_throws ArgumentError initial_state(r;coverages=Dict(:unknown=>Dict(:V=>1)))
    @test_throws ArgumentError initial_state(r;X=Dict("unknown"=>1.))
    @test_throws ArgumentError build_problem(r,(0.,1.);jac=true)
    @test_throws ArgumentError build_problem(r,(0.,1.);param_vjp=true)
    @test_throws ArgumentError build_problem(r,(0.,1.);jac_strategy=:reaction_sharded)
end
end
