module Interfaces

using ..ChemMechSim: ChemMechSim, Mechanism, SpeciesData, ChemUnits, canonical,
    ChemPhaseSystem, convenience_config, ExplicitReverse, rate_param
import ..ChemMechSim: extract_system, build_problem, simulate, state_index, needs_T
using DynamicQuantities: @u_str
using ModelingToolkit: ModelingToolkit, @variables, Num, getname, unknowns, parameters
using OrdinaryDiffEq: ODEProblem, solve, Tsit5

export GasPhase, Gas, SurfacePhase, Vacancy, Adsorbate, Inventory, Bath,
       InterfaceReaction, Interface, InterfaceInstance, GasFilm,
       Uptake, LocalGamma, EffectiveGamma, Velocity, Sticking, Desorption, DirectHit,
       AreaFlux, VolumeRate, Coefficient, SurfaceMassAction, interface_parameter,
       InterfaceRate, dependencies, rate_basis, evaluate, rate_parameter, surface_density, coverage,
       InterfaceSystem, couple, initial_state, vacancy_concentration, diagnostics, surface_coverages, surface_rates

include("phases.jl")
include("rates.jl")
include("mass_action.jl")
include("reactions.jl")
include("cantera.jl")
include("assembly.jl")
include("problem.jl")
include("diagnostics.jl")

end
