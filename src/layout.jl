struct _SpeciesSlot
    kind::Symbol
    phase::Symbol
    instance::Symbol
    species::String
    index::Int
    variable::Any
    unit::Symbol
    input::String
    weight::Float64
    sites::Int
    capacity::Float64
    area::Float64
end

struct _StateLayout
    volume::Union{Nothing,Float64}
    reference_volume::Float64
    normalized::Bool
    initial_volume::Union{Nothing,Float64}
    slots::Vector{_SpeciesSlot}
    gas::Dict{String,_SpeciesSlot}
    vacancies::Vector{_SpeciesSlot}
    bulk_volumes::Dict{Symbol,Union{Float64,Nothing}}
end

function _geometry(config, volume, reference_volume)
    fixed = config.constraint !== :constant_pressure
    normalized = isnothing(volume) && isnothing(reference_volume)
    vg = Interfaces._positive(something(volume, reference_volume, 1.0), ChemUnits.vol, "volume")
    ref = Interfaces._positive(something(reference_volume, 1.0), ChemUnits.vol, "reference_volume")
    return (; volume=fixed ? vg : nothing, reference_volume=ref, normalized=fixed && normalized,
            initial_volume=isnothing(volume) && !fixed ? nothing : vg)
end

"""
    state_layout(sys_or_reactor)

Return the dynamic species in actual MTK order. Each entry of `slots` gives
`kind`, `phase`, `instance`, `species`, `index`, `variable` and `unit=:mol`.
The fixed gas `volume` (nothing without gas or at constant pressure) and
`reference_volume` are in m³. Explicit bulk installations also expose
`bulk_volumes` by instance ID, with m³ for fixed volumes and `nothing` for
variable volumes. Use `volume(sol; instance)` for the latter. Reference volume defaults to 1 m³.
`normalized` marks a fixed box with no specified physical size.
"""
function state_layout(sys::ModelingToolkit.AbstractSystem)
    layout = ModelingToolkit.getmetadata(sys, _StateLayout, nothing)
    isnothing(layout) && throw(ArgumentError("expected a ChemMechSim system"))
    return layout::_StateLayout
end
state_layout(x) = state_layout(extract_system(x))

function _with_layout(sys, geom, mech, nvar, plan, locals)
    vars = ModelingToolkit.unknowns(sys)
    rows = Dict(v => i for (i,v) in pairs(vars))
    slots = _SpeciesSlot[]
    vacancies = _SpeciesSlot[]
    phase = isnothing(plan) ? Symbol(mech.gas_id) : plan.gas_id
    for sp in mech.species
        i = rows[ModelingToolkit.unwrap(nvar[sp.id])]
        input = isnothing(geom.volume) ? "n_" * sp.name : sp.name
        push!(slots, _SpeciesSlot(:gas, phase, phase, sp.name, i, vars[i], :mol, input,
                                  sp.molecular_weight, 0, NaN, NaN))
    end
    gas = Dict(s.species => s for s in slots)
    if !isnothing(plan)
        for inst in plan.instances, ref in inst.interface.refs
            ref isa Interfaces.LocalRef || continue
            surface = ref isa Interfaces.SurfaceRef
            kind = surface ? :surface : :inventory
            id = surface ? ref.phase.id : inst.interface.id
            area = inst.area_per_volume * geom.reference_volume
            cap = surface ? area * ref.phase.site_density : NaN
            sym = get(locals, (inst.id, ref), nothing)
            i = isnothing(sym) ? 0 : rows[ModelingToolkit.unwrap(sym)]
            slot = _SpeciesSlot(kind, id, inst.id, String(Interfaces._id(ref)), i,
                i == 0 ? nothing : vars[i], :mol, String(Interfaces._state_name(inst,ref)),
                NaN, Interfaces._sites(ref), cap, area)
            push!(i == 0 ? vacancies : slots, slot)
        end
    end
    sort!(slots; by=s -> s.index)
    layout = _StateLayout(geom.volume, geom.reference_volume, geom.normalized,
                          geom.initial_volume, slots, gas, vacancies, Dict{Symbol,Float64}())
    return ModelingToolkit.setmetadata(sys, _StateLayout, layout)
end

function _scale(layout, slot)
    slot.kind === :gas && return something(layout.volume, 1.0)
    slot.kind === :bulk && return layout.bulk_volumes[slot.instance]
    return layout.reference_volume
end

"""
    solver_abstol(x, tol; basis=:legacy, initial_volumes=nothing)

Convert a scalar, solver-order vector or named tuple of tolerances to solver
units. For example, `(default=1e-10, phase=Dict(:gas=>1e-12),
species=Dict((:gas,:gas,"OH")=>1e-18))`. Species override phases.
The default converts local concentration tolerances using each bulk instance's
initial volume. For variable bulk volumes supply `initial_volumes=u0.volumes`.
Problem construction does this automatically. Use `basis=:mol` for raw tolerances.
The legacy constant-pressure gas path always uses mol.
"""
function solver_abstol(x, tol; basis=:legacy, initial_volumes=nothing)
    basis in (:legacy, :mol) || throw(ArgumentError("abstol_basis must be :legacy or :mol"))
    sys = x isa ModelingToolkit.AbstractSystem ? x : extract_system(x)
    layout = state_layout(sys)
    n = length(ModelingToolkit.unknowns(sys))
    if tol isa NamedTuple
        haskey(tol,:default) && all(k -> k in (:default,:phase,:species),keys(tol)) ||
            throw(ArgumentError("expected default and optional phase and species tolerances"))
        values = fill(Float64(tol.default), n)
        for (phase,v) in get(tol,:phase,())
            any(s -> s.phase == Symbol(phase),layout.slots) || throw(ArgumentError("unknown phase $phase"))
            for s in layout.slots
                s.phase == Symbol(phase) && (values[s.index] = v)
            end
        end
        for (key,v) in get(tol,:species,())
            key isa Tuple && length(key) != 3 &&
                throw(ArgumentError("a species key requires (phase, instance, name)"))
            s = key isa Tuple ? _select(layout,key[3];phase=key[1],instance=key[2]) : _select(layout,key)
            s.index > 0 || throw(ArgumentError("$key has no solver row"))
            values[s.index] = v
        end
    elseif tol isa AbstractVector && length(tol) == n
        values = Float64.(tol)
    elseif tol isa Real
        values = fill(Float64(tol), n)
    else
        throw(ArgumentError("expected scalar or $n solver tolerances"))
    end
    if basis === :legacy
        for s in layout.slots
            if !isempty(layout.bulk_volumes)
                volumes = isnothing(initial_volumes) ? layout.bulk_volumes : initial_volumes
                V = volumes[s.instance]
                isnothing(V) && throw(ArgumentError("$(s.instance) needs initial_volumes or basis=:mol"))
                values[s.index] *= V
            else
                values[s.index] *= _scale(layout,s)
            end
        end
    end
    all(v -> isfinite(v) && v >= 0, values) || throw(ArgumentError("invalid absolute tolerance"))
    return values
end

function _tolerance_options(x, abstol, basis; initial_volumes=nothing)
    isnothing(abstol) && return (;)
    tol = solver_abstol(x, abstol; basis, initial_volumes)
    return (; abstol=all(==(first(tol)), tol) ? first(tol) : tol)
end
