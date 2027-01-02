module ChemMechSim

# Framework scaffold for ChemMechSim — MTK-first 气相化学机理建模框架.
# Architecture reference: the documentation site under docs/ (design specs are local dev docs, not shipped).

include("units.jl")
using .ChemUnits: canonical
export canonical

# —— Data layer (pure Julia, no MTK dependency) ——
include("data/types.jl")         # SpeciesID, SpeciesRole, R_GAS, P_STD
export SpeciesID, SpeciesRole, R_GAS, R_SI, P_STD

include("data/thermo.jl")         # ThermoModel (abstract), ThermoDatabase, NASA7
export ThermoModel, ThermoDatabase,
       NASA7,
       cp_over_R, h_over_RT, s_over_R, g_over_RT,
       cp_molar, h_molar, s_molar, g_molar,
       u_molar, cv_molar, u_over_RT, cv_over_R,
       KcData, equilibrium_constant, equilibrium_constant_dT

include("data/kinetics.jl")       # AbstractKinetics hierarchy
export AbstractKinetics, AbstractFalloff,
       ElementaryArrhenius, ThirdBodyArrhenius,
       TroeFalloff, SRIFalloff, LindemannFalloff, PlogRate, ChebyshevRate,
       TroeParams, SRIParams,
       plog_rate, plog_dkdT, plog_dkdP

include("data/reaction.jl")       # ReactionData, ReverseRatePolicy
export ReverseRatePolicy, Irreversible, ExplicitReverse, ThermoReverse,
       ReactionData, ReactionMeta

include("data/species.jl")        # SpeciesData
export SpeciesData

include("data/elements.jl")      # atomic masses + molecular_weight
export molecular_weight, ATOMIC_MASSES

import Catalyst: species, reactions
include("data/bulks.jl")
include("data/phases.jl")
export AbstractPhase, AbstractBulkPhase, AbstractInterfacePhase, BulkPhase,
       LiquidPhase, SolidPhase, GenericBulkPhase, bulk_instances
include("data/mechanism.jl")      # Mechanism
include("data/thermo_queries.jl")
include("data/gas_rates.jl")
export gas_rates
export cp, enthalpy, entropy, gibbs
export Mechanism, phases, species, reactions

include("config.jl")             # MechanismConfig
export MechanismConfig

# —— MTK / Catalyst / solver layer (the data layer above stays pure Julia) ——
using ModelingToolkit, Catalyst, OrdinaryDiffEq

# —— Interface stubs (implemented in later phase plans) ——
include("layout.jl")
export state_layout, solver_abstol
include("lowering.jl")
include("catalyst_interop.jl")
include("reactor.jl")
include("validation.jl")
include("io/cantera_units.jl")
include("io/thermo.jl")
export NASA9, Shomate, ConstantCp, PiecewiseGibbs
include("io/cantera_yaml.jl")
include("api.jl")
include("interfaces/Interfaces.jl")
import .Interfaces: initial_state, surface_rates, surface_coverages, diagnostics
export initial_state, surface_rates, surface_coverages, diagnostics
include("batch_inputs.jl")
include("bulk_kinetics.jl")
include("bulk_consistency.jl")
export BulkReaction, BulkRate, BulkThermo, EquilibriumReverse, bulk_rates, check_thermodynamic_consistency
include("bulk_geometry.jl")
export Implicit, Dynamic, Reservoir, PartialMolarVolume, FixedPressure, SharedPressure
include("bulk_reactor.jl")
include("bulk_inputs.jl")
import .Interfaces: coverage
include("queries.jl")
export amount, concentration, inventory, coverage, volume, mole_fraction, mass_fraction
export pressure, reservoir_exchange, volume_event

export lower_to_mtk, lower_reaction, rate_param, import_from_catalyst,
       ChemPhaseSystem, BatchReactor, convenience_config,
       validate, ValidationReport,
       simulate, build_problem, extract_system, generate_function, generate_jacobian,
       load_mechanism,
       convert_afactor, ea_to_J_per_mol,
       flat_params, flat_to_mtk, state_index,
       symbolic_kf, symbolic_rate, needs_T, needs_P, paramspec, body, rate_constant,
       ParamRole, AFactor, KTemp, KValue, Plain, afactor, ktemp, kvalue, plain

end # module
