include("platinum.jl")

function check_thermodynamics(c, states, temperature)
    function gas_density(f, u)
        T = temperature(u)
        return sum(u[i] * f(th, T; R=R_SI) for (i, th) in zip(c.ig, c.gasthermo))
    end
    positive(x) = isfinite(x) && x > 0
    @test all(u -> positive(temperature(u)), states)
    @test all(u -> positive(gas_density(cv_molar, u)), states)
    isnothing(c.iT) && return missing
    initial = first(states)
    U0 = gas_density(u_molar, initial)
    scale = gas_density(cv_molar, initial) * temperature(initial)
    return maximum(u -> abs(gas_density(u_molar, u) - U0), states) / scale
end

function compare(c, dir, label, T0, ar)
    adiabatic = !isnothing(c.iT)
    rows = readlines(joinpath(dir, "$label.csv"))
    @test split(rows[1], ',')[3:end] == [c.gases; "wall:" .* c.surface]
    reference = [parse.(Float64, split(row, ',')) for row in rows[2:end]]
    times = first.(reference)
    x = Dict("CH4"=>0.095, "O2"=>0.21, "AR"=>ar)
    cg = Dict(n=>get(x, n, 0.0) / sum(values(x)) * 101325 / (R_SI*T0) for n in c.gases)
    u0 = initial_state(c.model, cg; coverages=Dict(:wall=>Dict(c.refs["H(S)"]=>0.5)))
    chem = build_problem(c.model, u0, (0.0, 1.0); temperature=T0)
    @test chem.ps[:P_std] == 101325.0
    @test chem.ps[:R_gas] == R_SI
    sol = solve(
        chem,
        CVODE_BDF();
        abstol=1e-22,
        reltol=1e-11,
        saveat=times,
        save_everystep=false,
        maxiters=1000000,
    )
    @test successful_retcode(sol)
    @test sol.t ≈ times
    @test last(sol.t) == 1.0
    temperature(u) = adiabatic ? u[c.iT] : chem.ps[:T]
    @test temperature(first(sol.u)) == T0
    drift = temp = gas = surface = 0.0
    last_gas = 2 + length(c.gases)
    for (u, row) in zip(sol.u, reference)
        free = vacancy_concentration(c.model, :wall, u)
        θ = [free; u[c.ads] ./ state_layout(c.model).reference_volume] ./ c.cap
        drift = max(drift, abs(sum(θ)-1))
        temp = max(temp, abs(temperature(u)-row[2]))
        gas = max(gas, maximum(abs, u[c.ig] ./ state_layout(c.model).volume .- row[3:last_gas]))
        surface = max(surface, maximum(abs, θ .- row[last_gas+1:end]))
    end
    T_end = temperature(last(sol.u))
    final_error = abs(T_end - reference[end][2])
    U_drift = check_thermodynamics(c, sol.u, temperature)
    @info label gas surface temp final_error T_end drift U_drift samples=length(times)
    @test drift < 2e-15
    @test temp < (adiabatic ? 0.01 : 1e-9)
    @test final_error < (adiabatic ? 1e-5 : 1e-9)
    @test gas < (adiabatic ? 2e-5 : 1e-7)
    @test surface < (adiabatic ? 2e-6 : 1e-7)
    if adiabatic
        @test isfinite(U_drift)
    end
end

function check_platinum(dir)
    mech = load_mechanism(platinum_file; phase="gas", convention=:cantera)
    @testset "Pt $energy" for (energy, mixtures) in (
        (:isothermal, (("iso", 0.79),)),
        (:adiabatic, (("dil", 1.5), ("base", 0.79))),
    )
        c = assemble(mech, energy)
        @testset "$name$T" for (name, ar) in mixtures, T in (900, 1100)
            compare(c, dir, "$name$T", Float64(T), ar)
        end
    end
end

if haskey(ENV, "M7_REFERENCE_DIR")
    check_platinum(ENV["M7_REFERENCE_DIR"])
else
    mktempdir() do dir
        python = get(ENV, "PYTHON", "python3")
        generator = joinpath(@__DIR__, "..", "cantera_reference.py")
        run(`$python $generator --platinum-only --output $dir`)
        check_platinum(dir)
    end
end
