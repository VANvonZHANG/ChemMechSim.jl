module AmountTests
using ChemMechSim, ChemMechSim.Interfaces
using Test, OrdinaryDiffEq, SparseArrays, ForwardDiff
using ModelingToolkit: ModelingToolkit, unknowns, getname
using Catalyst: @reaction_network

function mechanism(; order=1, product=1, names=("A","B"))
    species = [SpeciesData(id=i, name=name, molecular_weight=0.014*atoms, elements=Dict("N"=>atoms))
               for (i,name,atoms) in zip((17,3),names,(product,order))]
    rx = ReactionData(reactants=Dict(17=>Float64(order)), products=Dict(3=>Float64(product)),
                      kinetics=ElementaryArrhenius(0.02,0,0))
    return Mechanism(; species, reactions=[rx])
end

const span = (0.,100.)
const grid = [0.,1.,10.,100.]
const c0 = Dict("A"=>2.0,"B"=>0.0)

@testset "B1 and B2 gas amount balances" begin
    m = mechanism()
    @test state_layout(BatchReactor(m)).normalized
    box = BatchReactor(m; mode=:fixedT,volume=.002)
    @test_throws ArgumentError build_problem(box,merge(c0,Dict("P"=>1e5)),span)
    @test state_layout(box).reference_volume == 1.0
    p0 = build_problem(box,c0,span;params=[extract_system(box).T=>297.0],abstol=1e-9)
    @test p0.u0[state_index(box,"P")] ≈ 2*297.0*m.gas_constant
    @test p0.kwargs[:abstol] == solver_abstol(box,1e-9)
    R = extract_system(box).R_gas
    @test_throws ArgumentError build_problem(box,c0,span;params=[R=>2*m.gas_constant])
    for jac in (false,true)
        p = build_problem(box,c0,span;jac,params=[R=>m.gas_constant])
        @test OrdinaryDiffEq.init(p,Tsit5()).opts.abstol == solver_abstol(box,1e-6)
        @test OrdinaryDiffEq.init(p,Tsit5();abstol=1e-20).opts.abstol == 1e-20
        @test solve(p,Tsit5()).u == simulate(box,span;u0=c0,jac).u
    end
    for V in (0.001,0.002,1.)
        r = BatchReactor(m; volume=V, mode=:fixedT)
        layout = state_layout(r)
        @test !layout.normalized
        sys = extract_system(r)
        @test length(layout.slots) == 2
        for s in layout.slots
            @test s.phase === s.instance === :gas
            @test s.unit === :mol
            @test isequal(s.variable, unknowns(sys)[s.index])
            @test ModelingToolkit.getmetadata(s.variable,ModelingToolkit.VariableUnit,nothing) == ChemMechSim.ChemUnits.mol
        end
        init = initial_state(r;temperature=298.15,concentrations=c0)
        @test init["A"] == 2
        p = build_problem(r, init, span; jac=true)
        ia, ib = (state_index(sys, name) for name in ("A","B"))
        @test p.u0[ia] == 2V
        @test p.u0[ib] == 0
        @test build_problem(r, span; temperature=298.15, amounts=Dict(:A=>2V)).u0 ≈ p.u0
        s = simulate(r, span; u0=init, jac=true, saveat=grid, abstol=1e-13,reltol=1e-10)
        @test s.retcode == ReturnCode.Success && s.t == grid
        gold = 2 .* exp.(-0.02 .* grid)
        @test maximum(abs,concentration(s,:A;phase=:gas) .- gold)/2 < 1e-6
        @test amount(s,:A) ≈ V .* gold rtol=1e-6
        @test inventory(s,:A) ≈ V .* s[sys.A]
        @test volume(s) == fill(V,length(grid))
        @test mole_fraction(s,:B) ≈ s[sys.X_B] ≈ 1 .- gold ./ 2
        @test mass_fraction(s,:A) ≈ s[sys.Y_A]
        @test maximum(abs,amount(s,:A) + amount(s,:B) .- 2V)/(2V) < 1e-8
        for (u,t) in zip(s.u,s.t)
            du = similar(u)
            p.f(du,u,p.p,t)
            @test du[ib] ≈ 0.02 * u[ia] rtol=1e-12
            @test du[ia] == -du[ib]
            @test u[state_index(sys,"P")] ≈ 2*298.15*m.gas_constant rtol=1e-12
        end
        tol = solver_abstol(r,(default=1e-8,phase=Dict(:gas=>1e-10),species=Dict(:A=>1e-12)))
        @test tol[ia] == 1e-12*V && tol[ib] == 1e-10*V && tol[state_index(sys,"P")] == 1e-8
        @test solver_abstol(r,tol; basis=:mol) == tol
        @test solver_abstol(r,fill(1e-8,3)) == solver_abstol(r,1e-8)
    end
end

@testset "Direct MTK, concentration events and input validation" begin
    V = 0.002
    r = BatchReactor(mechanism(); volume=V)
    layout = state_layout(r)
    sys = extract_system(r)
    a = layout.gas["A"]
    p = ODEProblem(sys,Dict(s.variable=>V*c0[s.species] for s in layout.slots),span)
    @test p.u0[a.index] == 0.004
    cb = DiscreteCallback((u,t,integrator) -> t == 1 && u[a.index]/V > 25,
                          integrator -> integrator.u[a.index] = V*25)
    s = simulate(r,(0.,2.);u0=Dict("A"=>50.,"B"=>0.),callback=cb,tstops=[1.])
    @test first(s.u)[a.index] == 0.1
    event = findlast(==(1.), s.t)
    @test amount(s,:A)[event] ≈ 0.05
    @test concentration(s,:A)[event] ≈ 25
    @test concentration(s,:A;t=1.5) ≈ 25 * exp(-0.01) rtol=1e-6
    restored = Dict(slot.species=>s.u[event][slot.index]/V for slot in layout.slots)
    @test build_problem(r,restored,(1.,2.)).u0 ≈ s.u[event]
    subset = simulate(r,(0.,1.);u0=c0,save_idxs=[2,1])
    @test_throws ArgumentError amount(subset,:A)
    for v in (0.,-1.,NaN,Inf)
        @test_throws ArgumentError BatchReactor(mechanism();volume=v)
        @test_throws ArgumentError BatchReactor(mechanism();reference_volume=v)
    end
    for v in (-1.,NaN,Inf)
        @test_throws ArgumentError build_problem(r, Dict("A"=>v,"B"=>0.),span)
    end
    @test_throws ArgumentError build_problem(r,Dict("A"=>1.),span)
    @test_throws ArgumentError initial_state(r;temperature=300.,concentrations=c0,amounts=c0)
    @test_throws ArgumentError initial_state(r;temperature=300.,mole_fractions=c0)
    @test_throws ArgumentError solver_abstol(r,[-1.,0.])
    tricky = BatchReactor(mechanism(names=("A","n_A"));volume=V)
    u = build_problem(tricky,Dict("A"=>3.,"n_A"=>5.),span).u0
    @test u[state_layout(tricky).gas["n_A"].index] == 5V
    @test u[state_layout(tricky).gas["A"].index] == 3V
end

@testset "Constant pressure changes volume without a dilution source" begin
    r = BatchReactor(mechanism(product=2); volume=.002, constraint=:constant_pressure,eos=:ideal_gas)
    init = initial_state(r;temperature=298.15, pressure=2R_GAS*298.15, mole_fractions=Dict(:A=>1.))
    @test init["n_A"] ≈ .004
    sys = extract_system(r)
    raw = Dict("n_A"=>.004,"n_B"=>0.)
    @test_throws ArgumentError build_problem(r,raw,span;params=[sys.P=>600R_GAS,sys.R_gas=>2R_GAS])
    @test_throws ArgumentError build_problem(r,init,span;params=[sys.R_gas=>2R_GAS])
    valid = build_problem(r,raw,span;params=[sys.P=>600R_GAS,sys.R_gas=>R_GAS])
    @test first(volume(solve(valid,Tsit5()))) ≈ .002
    s = simulate(r,span;u0=init,saveat=grid,reltol=1e-10,abstol=1e-15)
    @test amount(s,:A) ≈ 0.004 .* exp.(-0.02 .* grid) rtol=1e-6
    @test volume(s) ≈ (amount(s,:A) .+ amount(s,:B)) ./ 2
    @test concentration(s,:A) ≈ s[extract_system(r).A]
    legacy = BatchReactor(mechanism(product=2);constraint=:constant_pressure,eos=:ideal_gas)
    @test build_problem(legacy,Dict("n_A"=>.004,"n_B"=>0.),span).u0 ≈ first(s.u)
    @test_throws ArgumentError initial_state(legacy;temperature=298.15,pressure=1e5,X=Dict(:A=>1.))
    @test_throws ArgumentError build_problem(r,Dict("n_A"=>.004,"n_B"=>0.),span)
    mixed = initial_state(r;temperature=298.15,pressure=2R_GAS*298.15,mass_fractions=Dict(:A=>2.,:B=>1.))
    @test mixed["n_A"] ≈ mixed["n_B"] ≈ 0.002
    @test solver_abstol(r,1e-12) == fill(1e-12,2)
end

@testset "Finite inventory uses its own reference volume" begin
    air = GasPhase(:g,mechanism())
    a = Gas(air,:A)
    y = Inventory(:stored,composition_of=a)
    rx = InterfaceReaction(:transfer,[a=>1],[y=>1],VolumeRate(0.05))
    itf = Interface(:capture,adjacent=(air,),reactions=[rx])
    walls = [InterfaceInstance(id,itf;area_per_volume=2.) for id in (:left,:right)]
    V, ref = .002,.005
    model = couple(air,walls;volume=V,reference_volume=ref)
    init = initial_state(model,c0;inventories=Dict(:left=>Dict(y=>0.2)))
    p = build_problem(model,init,span;negative_tolerance=1e-8)
    @test OrdinaryDiffEq.init(p,Tsit5()).opts.abstol == solver_abstol(model,1e-18)
    @test OrdinaryDiffEq.init(p,Tsit5();abstol=1e-20).opts.abstol == 1e-20
    override = build_problem(model,init,span;abstol=1e-9)
    @test OrdinaryDiffEq.init(override,Tsit5()).opts.abstol == solver_abstol(model,1e-9)
    ia,iy = state_index(model.sys,"A"),state_index(model,:left,y)
    @test p.u0[ia] ≈ V*2
    @test p.u0[iy] ≈ ref*0.2
    du = similar(p.u0)
    p.f(du,p.u0,p.p,0.)
    d = diagnostics(model,p.u0,0.;instance_id=:left,gas=a,temperature=298.15)
    @test !d.normalized && d.volume == V && d.reference_volume == ref
    @test d.net ≈ 0.05 rtol=1e-12
    @test du[iy] ≈ ref*0.05 rtol=1e-12
    @test du[ia] ≈ -V*0.04-2ref*0.05 rtol=1e-12
    @test sum(du) ≈ 0. atol=1e-18
    for (i,scale) in ((ia,V),(iy,ref))
        trial = copy(p.u0)
        trial[i] = -0.9e-8*scale
        @test !p.kwargs[:isoutofdomain](trial,p.p,0.)
        trial[i] = -1.1e-8*scale
        @test p.kwargs[:isoutofdomain](trial,p.p,0.)
    end
    s = simulate(model,(0.,1.);u0=init,saveat=[0.,1.],abstol=1e-12,reltol=1e-10)
    @test s.retcode == ReturnCode.Success
    @test_throws ArgumentError amount(s,:stored)
    @test_throws ArgumentError concentration(s,:stored;instance=:left)
    @test inventory(s,:stored;instance=:left) ≈ [0.2,0.25]
    @test inventory(s,:A) ≈ concentration(s,:A) .* (V/ref)
    @test all(isapprox(sum(u),2V+ref*.2;rtol=1e-8) for u in s.u)
end

@testset "Adiabatic volume scaling, pressure and cross derivatives" begin
    function isomer(i,name,offset)
        coeff = (3.5,0.,0.,0.,0.,offset,0.)
        thermo = NASA7(coeff,coeff,200.,1000.,3500.)
        SpeciesData(;id=i,name,thermo,molecular_weight=.028,elements=Dict("N"=>2))
    end
    rx = ReactionData(reactants=Dict(1=>1.),products=Dict(3=>1.),
                      kinetics=ElementaryArrhenius(.1,0.,600R_GAS))
    m = Mechanism(species=[isomer(1,"A",0.),isomer(3,"B",-500.)],reactions=[rx])
    for mode in (:adiabatic_constV,:adiabatic_constP)
        ref = nothing
        for V in (1.,.002)
            r = BatchReactor(m;volume=V,mode)
            isoV = mode === :adiabatic_constV
            u0 = initial_state(r;temperature=600.,pressure=2R_GAS*600.,X=Dict(:A=>1.))
            p = build_problem(r,u0,span;jac=isoV)
            if isoV
                J = copy(p.f.jac_prototype)
                p.f.jac(J,p.u0,p.p,0.)
                rhs(u) = (du=similar(u); p.f(du,u,p.p,0.); du)
                expected = ForwardDiff.jacobian(rhs,p.u0)
                @test all(isapprox.(Matrix(J),expected;rtol=1e-5,atol=1e-11))
            end
            s = simulate(r,span;u0,saveat=grid,reltol=1e-10,abstol=1e-14,jac=isoV)
            @test s.retcode == ReturnCode.Success && s.t == grid
            T = s[extract_system(r).T]
            a,b = amount(s,:A),amount(s,:B)
            @test maximum(abs,a+b .- 2V)/(2V) ≤ 1e-8
            cp = isoV ? 2.5 : 3.5
            @test maximum(abs,T .- 600 .- (500/cp).*b./(2V))/600 ≤ 1e-8
            if isoV
                @test s[extract_system(r).P] ≈ 2R_GAS .* T rtol=1e-8
            else
                @test volume(s) ≈ V .* T ./ 600 rtol=1e-8
            end
            if isnothing(ref)
                ref = T
            else
                @test maximum(abs,T-ref)/600 ≤ 1e-6
            end
        end
    end
end

@testset "Catalyst progress in mol/s" begin
    rn = @reaction_network begin
        1.0, 2X + Y --> 3X
    end
    for (basis,rate) in ((:chemmechsim,24.),(:catalyst,12.))
        r = BatchReactor(import_from_catalyst(rn;rate_convention=basis);volume=2.)
        p = build_problem(r, Dict("X"=>2.,"Y"=>3.),span)
        ix,iy = (state_index(extract_system(r),n) for n in ("X","Y"))
        @test p.u0[[ix,iy]] == [4.,6.]
        du = similar(p.u0)
        p.f(du,p.u0,p.p,0.)
        @test du[[ix,iy]] == [rate,-rate]
    end
end

@testset "Amount Jacobian and parameter VJP" begin
    patterns = []
    for V in (1.,.002)
        r = BatchReactor(mechanism(order=2);volume=V)
        p = build_problem(r,c0,span;jac=true,param_vjp=true)
        rhs(u) = (du=similar(u); p.f(du,u,p.p,0.); du)
        J = copy(p.f.jac_prototype)
        p.f.jac(J,p.u0,p.p,0.)
        push!(patterns,findnz(J)[1:2])
        Jfd = ForwardDiff.jacobian(rhs,p.u0)
        @test Matrix(J) ≈ Jfd rtol=1e-12
        a,b = (state_layout(r).gas[n].index for n in ("A","B"))
        λ = zeros(2)
        λ[a],λ[b] = 0.2,0.7
        v = similar(λ)
        p.f.vjp(v,λ,p.u0,p.p,0.)
        @test v ≈ Jfd' * λ rtol=1e-12
        dp = similar(flat_params(p))
        p.f.vjp_p(dp,λ,p.u0,p.p,0.)
        @test only(dp) ≈ 1.2V rtol=1e-12
        function objective(k)
            du = similar(p.u0)
            p.f(du,p.u0,flat_to_mtk(p,[k]),0.)
            return sum(du .* λ)
        end
        @test only(dp) ≈ (objective(.020001)-objective(.019999))/2e-6 rtol=1e-5
    end
    @test first(patterns) == last(patterns)
end

end
