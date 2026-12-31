include("platinum.jl")

function compare(c, label, T0, ar)
    adiabatic = !startswith(label, "iso")
    rows = readlines("ct_$label.csv")
    @test split(rows[1], ',')[3:end] == [c.gases; c.surface]
    reference = [parse.(Float64, split(row, ',')) for row in rows[2:end]]
    times = first.(reference)
    x = Dict("CH4"=>0.095, "O2"=>0.21, "AR"=>ar)
    cg = Dict(n=>get(x, n, 0.0) / sum(values(x)) * 101325 / (R_SI*T0) for n in c.gases)
    u0 = initial_state(c.model, cg; coverages=Dict(:wall=>Dict(c.refs["H(S)"]=>0.5)))
    chem = build_problem(c.model, u0, (0.0, 1.0); temperature=T0)
    @test chem.ps[:P_std] == 101325.0
    @test chem.ps[:R_gas] == R_SI
    ode = ODEProblem(thermal(c, chem, adiabatic), [chem.u0; T0], (0.0, 1.0))
    sol = solve(
        ode,
        CVODE_BDF();
        abstol=1e-22,
        reltol=1e-11,
        saveat=times,
        save_everystep=false,
        maxiters=1000000,
    )
    @test successful_retcode(sol)
    @test sol.t ≈ times
    peak = zeros(43)
    drift = temp = 0.0
    for (u, row) in zip(sol.u, reference)
        free = vacancy_concentration(c.model, :wall, u)
        θ = [free; u[c.ads]] ./ c.cap
        drift = max(drift, abs(sum(θ)-1))
        temp = max(temp, abs(u[end]-row[2]))
        peak = max.(peak, abs.([u[c.ig]; θ] .- row[3:end]))
    end
    @info label temp drift gas=maximum(peak[1:32]) surface=maximum(peak[33:end])
    @test drift < 2e-15
    @test temp < (adiabatic ? 0.01 : 1e-9)
    @test abs(sol.u[end][end]-reference[end][2]) < 1e-5
    @test maximum(peak[1:32]) < (adiabatic ? 2e-5 : 1e-7)
    @test maximum(peak[33:end]) < (adiabatic ? 2e-6 : 1e-7)
end

mktempdir() do dir
    cd(dir) do
        python = get(ENV, "PYTHON", "python3")
        run(`$python $(joinpath(@__DIR__,"reference.py"))`)
        mech = load_mechanism("gas.yaml"; convention=:cantera)
        c = assemble(mech)
        @testset "Pt $label" for (label, T, ar) in (
            ("iso900", 900.0, 0.79),
            ("iso1100", 1100.0, 0.79),
            ("dil900", 900.0, 1.5),
            ("dil1100", 1100.0, 1.5),
            ("base900", 900.0, 0.79),
            ("base1100", 1100.0, 0.79),
        )
            compare(c, label, T, ar)
        end
    end
end
