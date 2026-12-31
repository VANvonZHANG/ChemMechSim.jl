const _CT_LENGTH = Dict("m"=>1., "cm"=>1e-2, "mm"=>1e-3, "km"=>1e3, "um"=>1e-6,
                        "micron"=>1e-6, "nm"=>1e-9, "angstrom"=>1e-10)
const _CT_AMOUNT = Dict("kmol"=>1e3, "mol"=>1., "molec"=>1/N_AVOGADRO, "molecule"=>1/N_AVOGADRO)
const _CT_TIME = Dict("s"=>1., "min"=>60., "ms"=>1e-3, "us"=>1e-6, "ns"=>1e-9, "hr"=>3600.)
const _CT_PRESSURE = Dict("Pa"=>1., "kPa"=>1e3, "MPa"=>1e6, "atm"=>ONE_ATM,
                          "bar"=>1e5, "mbar"=>100., "torr"=>ONE_ATM/760, "dyn/cm^2"=>0.1)
const _CT_ENERGY = Dict("J"=>1., "kJ"=>1e3, "MJ"=>1e6, "cal"=>4.184, "kcal"=>4184.,
                        "erg"=>1e-7, "eV"=>1.602176634e-19)

function _unit_scale(table, unit)
    get(table, unit) do
        throw(ArgumentError("unknown unit '$unit'"))
    end
end

function _value_unit(raw, default)
    if raw isa Real
        x, unit = Float64(raw), default
    else
        m = match(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:[Ee][+-]?\d+)?)\s*(.*)$", strip(string(raw)))
        isnothing(m) && throw(ArgumentError("invalid quantity '$raw'"))
        x = parse(Float64, m[1])
        unit = isempty(m[2]) ? default : replace(m[2], " "=>"")
    end
    isfinite(x) || throw(ArgumentError("nonfinite quantity '$raw'"))
    return x, unit
end

function _quantity(raw, default, kind, R)
    x, unit = _value_unit(raw, default)
    kind === :pressure && return x * _unit_scale(_CT_PRESSURE, unit)
    kind === :temperature && unit == "K" && return x
    kind === :activation && unit == "K" && return x * R
    kind === :activation && unit == "eV" && return x * _CT_ENERGY["eV"] * N_AVOGADRO
    if kind in (:heat_capacity, :energy, :activation)
        parts = split(unit, '/')
        if kind === :heat_capacity && length(parts) == 3 && "K" in parts
            filter!(!=("K"), parts)
        elseif kind === :heat_capacity || length(parts) != 2
            throw(ArgumentError("invalid $kind unit '$unit'"))
        end
        return x * _unit_scale(_CT_ENERGY, parts[1]) / _unit_scale(_CT_AMOUNT, parts[2])
    end
    throw(ArgumentError("invalid $kind unit '$unit'"))
end

function _units(parent, row, R)
    haskey(row, "units") || return parent
    change = Dict{String,String}(row["units"])
    units = merge(parent, change)
    for (key, u) in change
        if key == "length"
            _unit_scale(_CT_LENGTH, u)
        elseif key == "time"
            _unit_scale(_CT_TIME, u)
        elseif key == "quantity"
            _unit_scale(_CT_AMOUNT, u)
        elseif key == "energy"
            _unit_scale(_CT_ENERGY, u)
        elseif key == "activation-energy"
            _quantity(1, u, :activation, R)
        elseif key == "pressure"
            _unit_scale(_CT_PRESSURE, u)
        elseif key == "mass" && u in ("kg","g","mg")
        elseif key == "temperature" && u == "K"
        elseif key == "current" && u == "A"
        else
            throw(ArgumentError("unsupported units.$key = $u"))
        end
    end
    return units
end

_ea(x, u, R) = _quantity(x, get(u,"activation-energy",u["energy"]*"/"*u["quantity"]), :activation, R)

function _rate_value(x, u, length_power, amount_power, time_power=-1)
    value, unit = _value_unit(x, nothing)
    if isnothing(unit)
        return value * _CT_LENGTH[u["length"]]^length_power *
            _CT_AMOUNT[u["quantity"]]^amount_power * _CT_TIME[u["time"]]^time_power
    end
    dims = zeros(3)
    for part in eachsplit(unit, '*')
        for (i, token) in enumerate(eachsplit(part, '/'))
            token == "1" && continue
            fields = split(token, '^')
            length(fields) in (1,2) || throw(ArgumentError("invalid units $unit"))
            power = (i == 1 ? 1 : -1) * (length(fields) == 1 ? 1. : parse(Float64, fields[2]))
            key = fields[1]
            tables = (_CT_LENGTH, _CT_AMOUNT, _CT_TIME)
            j = findfirst(t -> haskey(t, key), tables)
            isnothing(j) && throw(ArgumentError("unknown unit '$key' in $unit"))
            dims[j] += power
            value *= tables[j][key]^power
        end
    end
    dims ≈ [length_power,amount_power,time_power] ||
        throw(ArgumentError("wrong dimensions '$unit', expected m^$length_power mol^$amount_power s^$time_power"))
    return value
end

function _arrhenius_values(raw, units, R, L, Q; sticking=false)
    if raw isa AbstractVector
        length(raw) == 3 || throw(ArgumentError("expected [A, b, Ea]"))
        raw = Dict(zip(("A","b","Ea"), raw))
    end
    u = _units(units, raw, R)
    for key in keys(raw)
        key in ("A","b","Ea","units","P") || throw(ArgumentError("unknown rate field $key"))
    end
    A = sticking ? _rate_value(raw["A"], u, 0, 0, 0) : _rate_value(raw["A"], u, L, Q)
    b = Float64(raw["b"])
    Ea = _ea(raw["Ea"], u, R)
    all(isfinite, (A,b,Ea)) || throw(ArgumentError("nonfinite Arrhenius parameter"))
    return A,b,Ea
end
