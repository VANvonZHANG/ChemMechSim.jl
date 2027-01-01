module CanteraComparison

using ChemMechSim, SHA, Test, YAML
using SciMLBase: successful_retcode
using Sundials: CVODE_BDF

const root = normpath(joinpath(@__DIR__, "..", ".."))
const data = joinpath(root, "examples", "mechanism")
const cases = YAML.load_file(joinpath(data, "interfaces", "cases.yaml"))
const reference_dir = get(ENV, "M7_REFERENCE_DIR", joinpath(root, "build", "cantera", "reference"))
const tol = cases["tolerances"]
const report_dir = get(ENV, "M7_REPORT_DIR", nothing)
reference(file) = joinpath(reference_dir, file)
area(w) = hasproperty(w, :radius) ? 4π*w.radius^2*w.number_density : w.area_per_volume
number(x) = parse(Float64, x)

function installation(spec)
    base = (; id=Symbol(spec["id"]), phase=spec["phase"])
    haskey(spec, "radius") && return (; base..., radius=spec["radius"], number_density=spec["number_density"])
    return (; base..., area_per_volume=spec["area_per_volume"])
end

function setup(case, balance)
    files = joinpath.(data, case["files"])
    vacancies = balance === :eliminate ? Dict("Pt_surf"=>"PT(S)") : Dict()
    mech = load_mechanism(files...; phase=get(case, "phase", nothing), vacancies)
    specs = cases["installations"][case["install"]]
    walls = installation.(specs)
    energy = Symbol(get(case, "energy", "isothermal"))
    reactor = BatchReactor(mech; surfaces=walls, energy, site_balance=balance, checks=true)
    gas = [sp.name for sp in mech.species]
    ig = [state_index(extract_system(reactor), n) for n in gas]
    iT = energy === :adiabatic ? state_index(extract_system(reactor), "T") : nothing
    return (; mech, reactor, walls, gas, ig, iT, energy, balance)
end

function report(file, fields...; header=false)
    isnothing(report_dir) && return
    open(joinpath(report_dir, file), header ? "w" : "a") do io
        println(io, join(fields, '\t'))
    end
end

function selection(label, c)
    for phase in phases(c.mech)
        gas = phase == c.mech.gas_id
        rows = reactions(c.mech; phase)
        nrev = count(r -> gas ? !(r.reverse_policy isa Irreversible) : r.reversible, rows)
        excluded = get(c.mech.excluded,phase,[])
        ids = gas ? ["gas"] : [String(w.id) for w in c.walls if w.phase == phase]
        reason = isempty(ids) ? "not installed" :
            isempty(excluded) ? "all selected" : join(unique(first(split(last(row), ':')) for row in excluded), ",")
        report("selection.tsv", label, phase, length(rows), nrev, length(excluded), join(ids, ","),
               length(rows)*length(ids), reason)
    end
end

function record(label, metric, value, bound, location)
    println(join(("M7", label, metric, value, bound, location), '\t'))
    valid = isfinite(value) && value <= bound
    report("results.tsv", label, metric, value, bound, location, valid ? "PASS" : "FAIL")
    @test valid
end

function check_thermo(label, mech)
    rows = split.(readlines(reference("thermo.tsv"))[2:end], '\t')
    @test length(rows) == 7*11
    @test mech.reference_pressure == 100000.0
    for (i, f) in enumerate((cp, enthalpy, entropy, gibbs))
        worst, where = -Inf, ""
        for row in rows
            T, phase, name = number(row[1]), row[2], row[3]
            x = f(mech, name, T; phase)
            ref = number(row[3+i])
            err = iszero(ref) ? abs(x) : abs(x-ref)/abs(ref)
            if !(err <= worst)
                worst, where = err, "$phase/$name at $T K"
            end
        end
        record(label, string(f), worst, tol["rates_rtol"], where)
    end
end

function probe(names)
    n = length(names)
    return Dict(name => i/sum(1:n) for (i,name) in enumerate(names))
end

function inputs(case)
    specs = cases["installations"][case["install"]]
    coverages = Dict(Symbol(w["id"])=>w["coverages"] for w in specs)
    return (; temperature=case["T"], pressure=case["P"], X=cases["mixtures"][case["X"]], coverages)
end

function probe_rates(c, case, T, state)
    (; mech, reactor, walls, ig) = c
    params = if state == "initial"
        inputs(case)
    else
        coverages = Dict(w.id=>probe([s.name for s in species(mech; phase=w.phase)]) for w in walls)
        (; temperature=T, pressure=case["P"], X=probe(c.gas), coverages)
    end
    p = build_problem(reactor, (0.,1.); params...)
    temperature = isnothing(c.iT) ? T : nothing
    values = Dict{String,Any}(String(w.id)=>surface_rates(reactor, w.id, p.u0; temperature) for w in walls)
    values["gas"] = gas_rates(mech, p.u0[ig] ./ state_layout(reactor).volume, T)
    return values
end

function check_rates(label, case, c)
    rows = split.(readlines(reference("$label.rates.tsv"))[2:end], '\t')
    probes = unique((number(row[1]), row[end]) for row in rows)
    @test length(probes) == (case["test"] == "CT8" ? 12 : 2)
    peaks = Dict{String,Tuple{Float64,String}}()
    for (T, state) in probes
        progress = probe_rates(c, case, T, state)
        for (id, rates) in progress
            refs = filter(r -> number(r[1]) == T && r[2] == id && r[end] == state, rows)
            gas = id == "gas"
            phase = gas ? c.mech.gas_id : only(w.phase for w in c.walls if String(w.id) == id)
            @test length(rates) == length(refs) == length(reactions(c.mech; phase))
            basis = gas ? "gas" : "surface"
            atol = tol[gas ? "gas_progress_atol_mol_m3_s" : "surface_progress_atol_mol_m2_s"]
            for (j, row) in enumerate(refs)
                @test parse(Int, row[3]) == j
                actual = rates[j]
                source = actual.source
                loc = "$id $(basename(source.file))/$(source.section)[$(source.index)] $(row[4]) at $T K ($state)"
                reversible = row[5] == "1"
                if !reversible
                    @test actual.reverse == actual.kr == 0.0
                end
                columns = gas ? 3 : reversible ? 6 : 5
                for i in 1:columns
                    field = (:forward, :reverse, :net, :kf, :kr, :Kc)[i]
                    value = getproperty(actual, field)
                    ref = number(row[5+i])
                    scale = field === :net ? max(abs(number(row[6])), abs(number(row[7]))) : abs(ref)
                    limit = i <= 3 ? max(scale, atol / tol["rates_rtol"]) : scale
                    err = iszero(limit) ? abs(value-ref) : abs(value-ref)/limit
                    isfinite(err) || error("nonfinite $field at $loc")
                    metric = "$basis.$field"
                    err > first(get(peaks, metric, (-Inf, ""))) && (peaks[metric] = (err, loc))
                end
            end
        end
    end
    for metric in sort!(collect(keys(peaks)))
        err, loc = peaks[metric]
        record("$label.$(c.balance)", metric, err, tol["rates_rtol"], loc)
    end
end

function physical_state(c, u)
    return [u[c.ig] ./ state_layout(c.reactor).volume; reduce(vcat, [surface_coverages(c.reactor,w.id,u) for w in c.walls])]
end

function check_balances(label, c, values, times)
    entries = copy(c.mech.species)
    factors = ones(length(entries))
    firstcol = length(entries) + 1
    for w in c.walls
        s = c.mech.surfaces[w.phase]
        append!(entries, s.species)
        append!(factors, area(w)*s.site_density ./ s.sites)
        drift, i = findmax(abs.(vec(sum(values[:, firstcol:length(entries)], dims=2)) .- 1))
        bound = c.balance === :eliminate ? 2e-15 : tol["balance_rtol"]
        record(label, "sites.$(w.id)", drift, bound, "$(times[i]) s")
        firstcol = length(entries) + 1
    end
    for el in sort!(unique(reduce(vcat, [collect(keys(s.elements)) for s in entries])))
        amount = values * (factors .* [get(s.elements, el, 0) for s in entries])
        iszero(first(amount)) && continue
        drift, i = findmax(abs.(amount .- first(amount)) ./ abs(first(amount)))
        record(label, "balance.$el", drift, tol["balance_rtol"], "$(times[i]) s")
    end
end

function check_energy(label, c, temperatures, values, times)
    R = c.mech.gas_constant
    density(f,i) = sum(values[i,j] * f(sp.thermo, temperatures[i]; R)
                         for (j,sp) in enumerate(c.mech.species))
    U = [density(u_molar,i) for i in eachindex(temperatures)]
    cv = [density(cv_molar,i) for i in eachindex(temperatures)]
    @test minimum(cv) > 0
    drift, i = findmax(abs.(U .- first(U)) ./ (first(cv)*first(temperatures)))
    record(label, "energy", drift, tol["balance_rtol"], "$(times[i]) s")
end

function compare_series(label, case, c, names, times, actual, ref, T, Tref)
    pt = case["test"] == "CT4"
    limits = pt ? tol["CT4"][String(c.energy)] : nothing
    gas_end = length(c.gas)
    for (metric, indices) in (("concentration_mol_m3", 1:gas_end), ("coverage", gas_end+1:length(names)))
        errors = abs.(actual[:,indices] .- ref[:,indices])
        err, ij = findmax(errors)
        where = "$(names[indices[ij[2]]]) at $(times[ij[1]]) s"
        if pt
            record(label, metric, err, limits[metric], where)
        elseif metric == "coverage"
            record(label, metric, err, tol["coverage_atol"], where)
        else
            bounds = [iszero(x) ? tol["zero_initial_concentration_atol_mol_m3"] :
                      abs(x)*tol["concentration_rtol_initial"] for x in ref[1,indices]]
            record(label, metric, err, bounds[ij[2]], where)
            @test all(errors .<= transpose(bounds))
        end
    end
    err, i = findmax(abs.(T .- Tref))
    cap = tol["temperature_rtol"]*first(Tref)
    record(label, "temperature_K", err, pt ? limits["temperature_K"] : cap, "$(times[i]) s")
    record(label, "final_K", abs(last(T)-last(Tref)), pt ? limits["final_K"] : cap, "$(last(times)) s")
    check_balances(label, c, actual, times)
    !isnothing(c.iT) && check_energy(label, c, T, actual, times)
end

function check_equilibrium(label, case, c, solution, temperatures)
    (; mech, reactor, walls) = c
    wall = only(walls)
    function residual(u, T, state)
        rates = surface_rates(reactor, wall.id, u; temperature=isnothing(c.iT) ? T : nothing)
        @test all(v -> v.forward > 0 && v.reverse > 0, rates)
        err, i = findmax(v -> abs(v.net)/max(v.forward, v.reverse), rates)
        row = rates[i].source
        record(label, state, err, tol["rates_rtol"], "$(row.equation) at $T K")
    end
    T = case["T"]
    x = cases["mixtures"][case["X"]]
    activity = x["H2"]/sum(values(x))*case["P"]/mech.reference_pressure
    g(name) = gibbs(mech, name, T; phase=wall.phase)
    μ = gibbs(mech, "H2", T) + 2g("U") + mech.gas_constant*T*log(activity)
    # Equality of chemical potentials gives θZ=zθU and θD=dθU².
    z = exp((μ - 2g("Z"))/(2*mech.gas_constant*T))
    d = exp((μ - g("D"))/(mech.gas_constant*T))
    free = 2 / (1 + z + sqrt((1+z)^2 + 4d))
    coverages = Dict(wall.id=>Dict("U"=>free, "Z"=>z*free, "D"=>d*free^2))
    p = build_problem(reactor, (0.,1.); temperature=T, pressure=case["P"], X=x, coverages)
    residual(p.u0, T, "equilibrium.chemical_potential")
    residual(last(solution.u), last(temperatures), "equilibrium.final")
end

function trajectory(label, case, c)
    (; reactor, mech, walls) = c
    names = [c.gas; ["$(w.id):$(s.name)" for w in walls for s in species(mech; phase=w.phase)]]
    rows = readlines(reference("$label.csv"))
    @test split(rows[1], ',') == ["time_s"; "T_K"; names]
    reference_matrix = stack(number.(split(r, ',')) for r in rows[2:end]; dims=1)
    times = reference_matrix[:,1]
    @test length(times) == (case["test"] == "CT4" ? (isnothing(c.iT) ? 302 : 2568) : 262)
    @test first(times) == 0 && last(times) == (case["test"] == "CT4" ? 1.0 : 10.0)
    reltol = case["test"] == "CT8" ? 1e-13 : 1e-11
    solution = simulate(reactor, (0., last(times)); inputs(case)..., solver=CVODE_BDF(),
        abstol=1e-22, reltol, maxiters=1000000, saveat=times, save_everystep=false)
    @test successful_retcode(solution)
    @test solution.t ≈ times && last(solution.t) == last(times)
    p = solution.prob
    T = isnothing(c.iT) ? fill(p.ps[:T], length(times)) : [u[c.iT] for u in solution.u]
    @test all(>(0), T)
    values = stack(physical_state(c,u) for u in solution.u; dims=1)
    compare_series("$label.$(c.balance)", case, c, names, times, values, reference_matrix[:,3:end], T, reference_matrix[:,2])
    if case["test"] == "CT5"
        @test maximum(values[:,findfirst(==("wall:N(s)"),names)]) > 0.9
    elseif label == "ozone"
        @test values[end,1] < 0.1*values[1,1] && values[end,2] > values[1,2]
        @test maximum(values[:,findfirst(==("dust:O3X"),names)]) > 0.8
    elseif case["test"] == "CT8"
        !isnothing(c.iT) && @test last(T) > first(T) + 0.5
        check_equilibrium("$label.$(c.balance)", case, c, solution, T)
    end
    case["test"] in ("CT6", "CT7", "CT9") || return nothing
    du = similar(p.u0)
    p.f(du,p.u0,p.p,0.)
    return (; names, values, rhs=physical_state(c,du))
end

function equivalent(results, a, b, alias=Dict())
    haskey(results,a) && haskey(results,b) || return
    lhs, rhs = results[a], results[b]
    indices = [only(findall(==(get(alias,n,n)),rhs.names)) for n in lhs.names]
    @test lhs.values[1,:] ≈ rhs.values[1,indices] rtol=1e-12
    @test lhs.rhs ≈ rhs.rhs[indices] rtol=1e-12
    @test maximum(abs, lhs.values .- rhs.values[:,indices]) < 1e-9
end

function compare(args)
    println("Julia ", VERSION, " ChemMechSim ", pkgversion(ChemMechSim), " ", pathof(ChemMechSim))
    config = cases["cases"]
    manifest = reference("SHA256SUMS")
    isfile(manifest) || error("Missing $manifest. Run python3 test/cantera_reference.py or set M7_REFERENCE_DIR to a generated directory.")
    expected = Set(file for case in values(config) for file in case["files"])
    push!(expected, "gri30.yaml", "interfaces/cases.yaml")
    for row in readlines(manifest)
        digest, file = split(row)
        file in expected || error("Unexpected or duplicate input in manifest: $file")
        delete!(expected, file)
        bytes2hex(sha256(read(joinpath(data, file)))) == digest || error("Stale reference input: $file")
    end
    isempty(expected) || error("Missing inputs in manifest: $expected")
    selected = sort!([k for (k,v) in config if isempty(args) || k in args || v["test"] in args])
    all(arg -> haskey(config,arg) || any(v->v["test"]==arg,values(config)), args) ||
        error("specify CT4 through CT9 or a case in cases.yaml")
    isnothing(report_dir) || mkpath(report_dir)
    report("selection.tsv", "case", "phase", "selected", "reversible", "excluded",
           "instances", "assembled", "reason"; header=true)
    report("results.tsv", "case", "metric", "max_error", "limit", "location", "status"; header=true)
    results = Dict()
    cache = Dict()
    @testset "Cantera 3.2.0" begin
        for name in selected
            case = config[name]
            test = case["test"]
            balances = test == "CT4" ? (:explicit, :eliminate) : (:explicit,)
            @testset "$test $name $balance" for balance in balances
                key = (case["files"], case["install"], get(case,"energy","isothermal"), balance)
                c = get!(cache, key) do
                    setup(case, balance)
                end
                label = "$name.$balance"
                println("M7 case ", label, " ", test, " phase rows ",
                    [(p, length(reactions(c.mech; phase=p)), length(get(c.mech.excluded,p,[]))) for p in phases(c.mech)],
                    " installed ", [w.id=>length(reactions(c.mech; phase=w.phase)) for w in c.walls])
                selection(label, c)
                if name == "base900" && balance === :explicit
                    @test_logs (:warn, r"300.0 K.*900.0 K.*Using 900.0 K") initial_state(c.reactor; temperature=900.)
                    @test_logs (:warn, r"300.0 K.*900.0 K.*Using 300.0 K") initial_state(c.reactor)
                    @test c.mech.gas_state["T"] == 300. && c.mech.surfaces["Pt_surf"].state["T"] == 900.
                end
                flush(stdout)
                test == "CT8" && name == "film" && check_thermo(label, c.mech)
                check_rates(name, case, c)
                result = trajectory(name, case, c)
                flush(stdout)
                isnothing(result) || (results[name] = result)
            end
        end
        equivalent(results, "combined", "external")
        equivalent(results, "combined", "split")
        equivalent(results, "ozone", "cgs")
        equivalent(results, "ozone", "renamed", Dict("O3"=>"oxidant", "O2"=>"diatomic",
                   "dust:V"=>"dust:free", "dust:O3X"=>"dust:bound", "dust:OX"=>"dust:atom"))
    end
end

compare(ARGS)

end
