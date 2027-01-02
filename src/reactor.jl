"A ChemPhaseSystem wraps a lowered MTK ODESystem with its source Mechanism and config."
struct ChemPhaseSystem
    sys::Any          # an mtkcompile'd ModelingToolkit.ODESystem
    mech::Mechanism
    config::MechanismConfig
    consistency::Union{Nothing,Symbol}
end
ChemPhaseSystem(sys, mech, config) = ChemPhaseSystem(sys, mech, config, nothing)

"Build a ChemPhaseSystem from a Mechanism (lowers with the given config).
 `checks` is forwarded to `lower_to_mtk` (default true; pass false for large
 mechanisms whose inlined K_c (NASA7) reverse-rate terms trip MTK's unit
 validator — the equations are dimensionally correct, the check just cannot
 fold the long ifelse(T<=Tmid,...) chains). See examples/aramco_ignition.jl."
function ChemPhaseSystem(mech::Mechanism; config::MechanismConfig=MechanismConfig(),
                         checks::Bool=true, volume=nothing, reference_volume=nothing, consistency=nothing)
    if _uses_bulk_models(mech) || !isnothing(consistency)
        _check_bulk_network(mech,mech)
        consistency = something(consistency,:warn)
    end
    return ChemPhaseSystem(lower_to_mtk(mech; config, checks, volume, reference_volume), mech, config, consistency)
end

"Build a ChemPhaseSystem from a Catalyst ReactionSystem (imports, then lowers)."
function ChemPhaseSystem(rn; config::MechanismConfig=MechanismConfig(), checks::Bool=true, volume=nothing, reference_volume=nothing)
    return ChemPhaseSystem(import_from_catalyst(rn); config=config, checks=checks, volume, reference_volume)
end

"A batch of installed phases for simulation."
struct BatchReactor{P}
    phase::P
    name::Symbol
end

"""Build a `BatchReactor` from a `Mechanism`.

    BatchReactor(mech; mode=nothing, energy=:isothermal, constraint=:none,
                 eos=:off, thermo_data=:none, reverse_rate=:irreversible,
                 state_basis=:concentration, checks=true, name=:batch,
                 surfaces=nothing, site_balance=:explicit, volume=nothing, reference_volume=nothing)

    BatchReactor(mech; gas, bulks, reference_volume, total_volume=nothing, consistency=:warn)

Use `bulks` to install bulk instances. Each named tuple gives a phase,
an optional ID, geometry and optional initial composition. A bulk volume can
be fixed, time dependent, a function of time and local amounts, or a
`PartialMolarVolume`. Set `total_volume` to give the gas the remaining space.
Install `FixedPressure` or `SharedPressure` on an instance to set current pressure.
New bulk networks share one temperature. Omit `gas` on gas-free mechanisms.

Both volumes are in m³. The fixed reference volume defaults to 1 m³. Gas volume
defaults to the reference volume at fixed volume. At constant pressure, `volume`
specifies the initial size only. Solver species states always use mol.

For a multiphase mechanism, set `surfaces` to a list of instance specifications.
Each one gives a phase name, an optional unique id and either area per volume
or radius and number density in SI units. Use an empty list to select only the gas.
Coupled systems support isothermal and adiabatic constant-volume operation.

Gas-only keyword arguments mirror `MechanismConfig` (defaults = the `:kinetic` zero-point);
pass `mode` to select a convenience preset (`:kinetic`, `:fixedT`,
`:adiabatic_constV`, `:adiabatic_constP`) — when given it overrides the
individual layer kwargs. `checks` forwards to `lower_to_mtk` (pass `false` for
very large mechanisms; see the `ChemPhaseSystem` constructor note).

# Example
reactor = BatchReactor(load_mechanism("examples/mechanism/gri30.yaml");
                       mode=:adiabatic_constV)
"""
function BatchReactor(mech::Mechanism;
        mode::Union{Symbol,Nothing}=nothing,
        energy::Symbol=:isothermal,
        constraint::Symbol=:none,
        eos::Symbol=:off,
        thermo_data::Symbol=:none,
        reverse_rate::Symbol=:irreversible,
        state_basis::Symbol=:concentration,
        checks::Bool=true,
        name::Symbol=:batch, surfaces=nothing, site_balance=:explicit,
        volume=nothing, reference_volume=nothing, gas=missing, bulks=nothing, consistency=nothing,
        total_volume=nothing)
    consistency in (nothing,:warn,:error,:off) || throw(ArgumentError("invalid consistency mode $consistency"))
    if !isempty(mech.surfaces) && isnothing(surfaces)
        _require_gas_selection(mech)
    end
    install_bulks = isnothing(bulks) ? !isempty(mech.bulks) : !isempty(bulks)
    if install_bulks || !ismissing(gas) || isnothing(mech.gas_id) || !isnothing(total_volume)
        isnothing(surfaces) || isempty(surfaces) ||
            throw(ArgumentError("joint bulk and surface installation is not supported"))
        mode in (nothing, :kinetic, :fixedT) && energy === :isothermal &&
            constraint in (:none, :constant_volume) && state_basis === :concentration &&
            eos in (:off, :ideal_gas) && thermo_data === :none &&
            reverse_rate === :irreversible && site_balance === :explicit ||
            throw(ArgumentError("bulk instances require isothermal kinetics"))
        return _install_bulks(mech, gas, bulks; name, checks, volume, reference_volume, eos,
                               constraint, total_volume, consistency=something(consistency,:warn))
    end
    if !isnothing(surfaces) && !isempty(surfaces)
        isnothing(consistency) || throw(ArgumentError("consistency requires bulk or gas-only installation"))
        return _install(mech, surfaces; name, mode, energy, constraint, eos, state_basis,
                        thermo_data, reverse_rate, checks, site_balance, volume, reference_volume)
    end
    if !isempty(mech.surfaces) || !isempty(mech.bulks)
        mech = _gas_only(mech)
        if energy === :adiabatic && isnothing(mode) && constraint === :none
            constraint = :constant_volume
        end
    end
    config = isnothing(mode) ?
        MechanismConfig(energy=energy, constraint=constraint, eos=eos,
                        thermo_data=thermo_data, reverse_rate=reverse_rate,
                        state_basis=state_basis) :
        convenience_config(mode)
    phase = ChemPhaseSystem(mech; config, checks, volume, reference_volume, consistency)
    return BatchReactor(phase, name)
end

"Wrap an existing ChemPhaseSystem as a BatchReactor (config is unchanged)."
BatchReactor(phase::ChemPhaseSystem; name::Symbol=:batch) = BatchReactor(phase, name)

"Build a BatchReactor from a Catalyst ReactionSystem (imports, then wraps)."
BatchReactor(rn; kwargs...) = BatchReactor(import_from_catalyst(rn); kwargs...)

"Construct a BatchReactor from a mechanism object, not a file path."
BatchReactor(s::AbstractString; kwargs...) =
    error("BatchReactor: cannot build from a mechanism-file path (\"$s\"); " *
          "load it first with `load_mechanism(path)` and pass the resulting Mechanism " *
          "(or pass a Catalyst ReactionSystem).")

Base.show(io::IO, r::BatchReactor{ChemPhaseSystem}) =
    print(io, "BatchReactor(:$(r.name), energy=$(r.phase.config.energy), " *
              "constraint=$(r.phase.config.constraint))")

const _CONVENIENCE_MODES = Dict{Symbol,MechanismConfig}(
    :kinetic          => MechanismConfig(),
    :fixedT           => MechanismConfig(energy=:isothermal,  constraint=:constant_volume,
                                         eos=:ideal_gas, thermo_data=:nasa7, reverse_rate=:explicit),
    :adiabatic_constV => MechanismConfig(energy=:adiabatic,   constraint=:constant_volume,
                                         eos=:ideal_gas, thermo_data=:nasa7, reverse_rate=:thermo_equilibrium),
    :adiabatic_constP => MechanismConfig(energy=:adiabatic,   constraint=:constant_pressure,
                                         eos=:ideal_gas, thermo_data=:nasa7, reverse_rate=:thermo_equilibrium),
)

"""Map a convenience-mode symbol to its MechanismConfig.
 Known modes: :kinetic, :fixedT, :adiabatic_constV, :adiabatic_constP.
 When `mode` is passed to BatchReactor it overrides the individual
 energy/constraint/eos/thermo_data/reverse_rate/state_basis kwargs.

# Example
cfg = convenience_config(:adiabatic_constV)   # :kinetic | :fixedT | :adiabatic_constV | :adiabatic_constP
"""
function convenience_config(mode::Symbol)
    haskey(_CONVENIENCE_MODES, mode) ||
        error("convenience_config: unknown mode :$mode; known modes: " *
              "$(sort(collect(keys(_CONVENIENCE_MODES))))")
    return _CONVENIENCE_MODES[mode]
end
