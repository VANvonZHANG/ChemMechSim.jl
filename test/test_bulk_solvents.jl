module BulkSolvents
using ChemMechSim, Test
using OrdinaryDiffEq: ReturnCode

const T0 = 298.15
const V = 1e-3
const A0, W0 = 1e-3, 1e-2
const k, cW = 0.01, 10.
const grid = [0., 1., 10., 30., 100.]

const a = SpeciesData(id=17, name="A", elements=Dict("C"=>1))
const w = SpeciesData(id=3, name="W", elements=Dict("H"=>2,"O"=>1))
const b = SpeciesData(id=9, name="B", elements=Dict("C"=>1,"H"=>2,"O"=>1))
const dry_b = SpeciesData(id=9, name="B", elements=Dict("C"=>1))
const hydration = ReactionData(reactants=Dict(17=>1.,3=>1.), products=Dict(9=>1.),
                               kinetics=ElementaryArrhenius(k,0.,0.))
const release = ReactionData(reactants=Dict(9=>1.), products=Dict(17=>1.,3=>1.),
                             kinetics=ElementaryArrhenius(0.1,0.,0.))
const effective = ReactionData(reactants=Dict(17=>1.), products=Dict(9=>1.),
                               kinetics=ElementaryArrhenius(0.1,0.,0.))

function batch(solvent; reaction=hydration, amounts=(A=A0,), volume=V, standard=1000.)
    species = reaction === effective ? [a,dry_b] : [a,w,b]
    aq = LiquidPhase(:aq; species, reactions=[reaction], standard_concentration=standard)
    m = Mechanism(; bulks=[aq])
    return BatchReactor(m; bulks=[(; phase=:aq, solvent, volume, amounts)])
end

function trajectory(r)
    s = simulate(r, (0.,last(grid)); temperature=T0, saveat=grid)
    @test s.retcode == ReturnCode.Success
    @test s.t == grid
    return s
end

function compare(label, quantity, actual, expected, scale, limit)
    error, i = findmax(abs.(actual .- expected) ./ scale)
    @test error <= limit
    println("B11 ", label, " maximum ", (; instance=:aq, quantity, seconds=grid[i],
                                           actual=actual[i], expected=expected[i], error, limit))
end

function check_solutes(label, s, expected_A)
    nA, nB = amount(s,:A), amount(s,:B)
    compare(label, "A mol", nA, expected_A, A0, 1e-6)
    compare(label, "B mol", nB, A0 .- expected_A, A0, 1e-6)
    compare(label, "C mol", nA+nB, fill(A0,length(grid)), A0, 1e-8)
    return nA, nB
end

@testset "B11 finite water inventory" begin
    r = batch(Dynamic(:W); amounts=(A=A0,W=W0))
    s = trajectory(r)
    @test sort([slot.species for slot in state_layout(s).slots]) == ["A","B","W"]
    nW = amount(s,:W)
    @test nW == [u[state_index(r,:W)] for u in s.u]
    q = (A0/W0) .* exp.((-k*(W0-A0)/V) .* grid)
    nA, nB = check_solutes("dynamic", s, (W0-A0) .* q ./ (1 .- q))
    compare("dynamic", "W mol", nW, (W0-A0) ./ (1 .- q), W0, 1e-6)
    compare("dynamic", "W consumed mol", W0 .- nW, nB, A0, 1e-8)
    compare("dynamic", "H mol", 2 .* (nW+nB), fill(2W0,length(grid)), 2W0, 1e-8)
    compare("dynamic", "O mol", nW+nB, fill(W0,length(grid)), W0, 1e-8)
    rows = [state_index(r,id) for id in (:A,:W,:B)]
    observed = map(s.u,grid) do u,t
        du = similar(u)
        s.prob.f(du,u,s.prob.p,t)
        dA,dW,dB = du[rows]
        @test dA == dW == -dB
        dB
    end
    rate = k .* nA .* nW ./ V
    compare("dynamic", "progress mol/s", observed, rate, rate, 1e-12)
    @test_throws ArgumentError reservoir_exchange(s; instance=:aq)
end

@testset "B11 signed water exchange" begin
    fixed = Reservoir(:W; concentration=cW)
    activity = Reservoir(:W; activity=0.01)
    for (label,solvent,rx) in (("concentration",fixed,hydration),
                               ("activity",activity,hydration), ("release",fixed,release))
        producing = rx === release
        init = producing ? (B=A0,) : (A=A0,)
        s = trajectory(batch(solvent; reaction=rx, amounts=init))
        @test sort([slot.species for slot in state_layout(s).slots]) == ["A","B"]
        @test_throws "W" amount(s,:W; instance=:aq)
        @test all(isapprox.(concentration(s,:W), cW; rtol=1e-12))
        remaining = A0 .* exp.((-k*cW) .* grid)
        nA, nB = check_solutes(label, s, producing ? A0 .- remaining : remaining)
        flow = reservoir_exchange(s; instance=:aq)
        rate = producing ? -0.1 .* nB : (k*cW) .* nA
        compare(label, "W supply mol/s", flow.rate, rate, abs.(rate), 1e-12)
        supplied = producing ? remaining .- A0 : A0 .- remaining
        compare(label, "W supplied mol", flow.cumulative, supplied, A0, 1e-6)
        @test iszero(first(flow.cumulative))
        ΔB = nB .- first(nB)
        compare(label, "O gain mol", ΔB, flow.cumulative, A0, 1e-8)
        compare(label, "H gain mol", 2 .* ΔB, 2 .* flow.cumulative, 2A0, 1e-8)
        point = reservoir_exchange(s; instance=:aq, t=grid[3])
        @test point.rate ≈ flow.rate[3] rtol=1e-12
        @test point.cumulative ≈ flow.cumulative[3] rtol=1e-12
    end
end

@testset "B11 implicit solvent with effective first-order kinetics" begin
    s = trajectory(batch(Implicit(); reaction=effective))
    @test sort([slot.species for slot in state_layout(s).slots]) == ["A","B"]
    @test length(first(s.u)) == 2
    @test_throws "W" concentration(s,:W)
    check_solutes("implicit", s, A0 .* exp.(-0.1 .* grid))
end

@testset "B11 required solvent data and volume closure" begin
    r = batch(Dynamic(:W); amounts=(A=A0,W=W0))
    @test_throws "W in amounts" initial_state(r; temperature=T0, amounts=(A=A0,))
    @test_throws "W in concentrations" initial_state(r; temperature=T0, concentrations=(A=1.,))
    @test initial_state(r; temperature=T0, amounts=(A=A0,W=0.))[:aq,:W] == 0.
    @test_throws "unknown solvent species W" batch(Dynamic(:W); reaction=effective)
    @test_throws "implicit solvent W" batch(Implicit(:W))
    @test_throws "unknown solvent species W" batch(Reservoir(:W; concentration=cW); reaction=effective)
    @test_throws "standard_concentration" batch(Reservoir(:W; activity=0.01); standard=nothing)
    @test_throws "concentration or activity" Reservoir(:W)
    @test_throws "concentration or activity" Reservoir(:W; concentration=cW, activity=0.01)
    for bad in (-1.,Inf,NaN)
        @test_throws "concentration" Reservoir(:W; concentration=bad)
        @test_throws "activity" Reservoir(:W; activity=bad)
    end
    fixed = Reservoir(:W; concentration=cW)
    r = batch(fixed)
    report = check_thermodynamic_consistency(r; temperature=T0, mode=:error)
    @test any(row -> row.reason === :open_reservoir, report.instances[:aq].skipped)
    @test report.instances[:aq].status === :no_cycle
    @test_throws "reservoir W" initial_state(r; temperature=T0, amounts=(A=A0,W=W0))
    @test_throws "complete composition" initial_state(r; temperature=T0, mole_fractions=(A=1.,), total_amount=A0)
    partial = (A=20e-6,B=40e-6)
    @test_throws "background" batch(fixed; volume=PartialMolarVolume(partial))
    @test_throws "dynamic species" batch(fixed; volume=PartialMolarVolume(
        (;partial...,W=18e-6); background=999.98e-6))
    s = trajectory(batch(fixed; volume=PartialMolarVolume(partial; background=999.98e-6)))
    @test volume(s; t=0.) ≈ V rtol=1e-12
    expected = 999.98e-6 .+ 20e-6 .* amount(s,:A) .+ 40e-6 .* amount(s,:B)
    compare("reservoir", "volume m³", volume(s), expected, expected, 1e-8)
end
end
