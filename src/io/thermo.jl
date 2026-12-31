function _thermo_coefficients(row, n, model)
    row isa AbstractVector && length(row) == n && all(x -> x isa Real && isfinite(x), row) ||
        throw(ArgumentError("$model data requires $n finite coefficients per interval"))
    return ntuple(i -> Float64(row[i]), n)
end

function _read_thermo(dict, units, R)
    model = dict["model"]
    temperature(x) = _quantity(x, get(units, "temperature", "K"), :temperature, R)
    energy_unit = get(units, "energy", "J") * "/" * get(units, "quantity", "kmol")
    energy(x) = _quantity(x, energy_unit, :energy, R)
    heat_capacity(x) = _quantity(x, energy_unit * "/K", :heat_capacity, R)
    if model in ("NASA7", "NASA9", "Shomate")
        temps = Float64[temperature(t) for t in dict["temperature-ranges"]]
        length(temps) >= 2 && first(temps) >= 0 && all(>(0), diff(temps)) &&
            (model == "NASA9" || length(temps) <= 3) ||
            throw(ArgumentError("$model has invalid temperature-ranges $temps"))
        data = dict["data"]
        length(data) == length(temps)-1 ||
            throw(ArgumentError("$model data must have one row per temperature interval"))
        if model == "NASA9"
            return NASA9(temps, [_thermo_coefficients(row, 9, model) for row in data])
        end
        coeffs = [_thermo_coefficients(row, 7, model) for row in data]
        model == "Shomate" && return Shomate(temps, coeffs, R)
        return NASA7(first(coeffs), last(coeffs), first(temps), temps[2], last(temps))
    end
    model in ("constant-cp", "piecewise-Gibbs") ||
        throw(ArgumentError("unsupported thermo model \"$model\""))
    Tlow = haskey(dict, "T-min") ? temperature(dict["T-min"]) : 0.0
    Thigh = haskey(dict, "T-max") ? temperature(dict["T-max"]) : Inf
    0 <= Tlow < Thigh || throw(ArgumentError("$model requires 0 ≤ T-min < T-max"))
    h0 = energy(get(dict, "h0", 0.0))
    if model == "constant-cp"
        T0 = temperature(get(dict, "T0", 298.15))
        T0 > 0 || throw(ArgumentError("constant-cp T0 must be positive"))
        return ConstantCp(T0, h0, heat_capacity(get(dict, "s0", 0.0)),
                          heat_capacity(get(dict, "cp0", 0.0)), Tlow, Thigh, R)
    end
    dimless = get(dict, "dimensionless", false)
    dimless isa Bool || throw(ArgumentError("piecewise-Gibbs dimensionless must be boolean"))
    data = dict["data"]
    data isa AbstractDict && length(data) >= 2 ||
        throw(ArgumentError("piecewise-Gibbs data requires at least two temperature nodes"))
    points = Tuple{Float64,Float64}[]
    for (key, value) in data
        T = temperature(key)
        G = dimless ? Float64(value)*R*T : energy(value)
        isfinite(G) && T > 0 || throw(ArgumentError("invalid piecewise-Gibbs data at $key K"))
        push!(points, (T, G))
    end
    sort!(points)
    nodes = first.(points)
    allunique(nodes) || throw(ArgumentError("duplicate piecewise-Gibbs temperature node"))
    return PiecewiseGibbs(nodes, last.(points), h0, Tlow, Thigh, R)
end
