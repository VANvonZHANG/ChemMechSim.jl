# API reference

Every exported symbol, grouped by source layout. The ten entry points most users need:
`load_mechanism`, `BatchReactor`, `simulate`, `build_problem`, `extract_system`,
`lower_to_mtk`, `MechanismConfig`, `convenience_config`, `validate` (plus the
`rate_type_handlers` keyword of `load_mechanism` for parsing custom rate types).

## Data layer

```@docs
SpeciesID
SpeciesRole
R_GAS
R_SI
P_STD
ATOMIC_MASSES
molecular_weight
SpeciesData
ReactionData
ReactionMeta
ChemMechSim.rate_powers
ChemMechSim.effective_order
ReverseRatePolicy
Irreversible
ExplicitReverse
ThermoReverse
EquilibriumReverse
BulkReaction
BulkRate
BulkThermo
bulk_rates
check_thermodynamic_consistency
Mechanism
AbstractPhase
AbstractBulkPhase
BulkPhase
AbstractInterfacePhase
LiquidPhase
SolidPhase
GenericBulkPhase
bulk_instances
Implicit
Dynamic
Reservoir
PartialMolarVolume
FixedPressure
SharedPressure
phases
species
reactions
```

## Thermodynamics

```@docs
ThermoModel
NASA7
NASA9
Shomate
ConstantCp
PiecewiseGibbs
cp
enthalpy
entropy
gibbs
KcData
ThermoDatabase
cp_over_R
h_over_RT
s_over_R
g_over_RT
u_over_RT
cv_over_R
cp_molar
h_molar
s_molar
g_molar
u_molar
cv_molar
equilibrium_constant
equilibrium_constant_dT
```

## Kinetics hierarchy

```@docs
AbstractKinetics
ElementaryArrhenius
ThirdBodyArrhenius
AbstractFalloff
LindemannFalloff
TroeFalloff
TroeParams
SRIFalloff
SRIParams
PlogRate
plog_rate
plog_dkdT
plog_dkdP
ChebyshevRate
```

## Units

```@docs
ChemMechSim.ChemUnits
ChemMechSim.ChemUnits.canonical
```

## Configuration

```@docs
MechanismConfig
convenience_config
```

## Solve API

```@docs
simulate
build_problem
extract_system
generate_function
generate_jacobian
state_layout
solver_abstol
amount
concentration
inventory
volume
pressure
reservoir_exchange
volume_event
mole_fraction
mass_fraction
coverage
ChemPhaseSystem
BatchReactor
```

## Adjoint gradients

The flat parameter channel and the symbol-indexed objective helper — see the README
"Adjoint gradients" recipe for the full pinned configuration.

```@docs
flat_params
flat_to_mtk
state_index
```

### Tape-free parameter VJP (`param_vjp`)

For isothermal mechanisms on the reaction-sharded Jacobian path,
`build_problem(...; jac = true, param_vjp = true)` attaches a generated `vjp_p`
(plus the `vjp` state that routes it): the adjoint parameter gradient is assembled
from Sᵀλ and a per-reaction local ForwardDiff over the rate kernels, so
SciMLSensitivity's AD tape — and any parameter-Jacobian materialization — is
skipped entirely. The temperature-parameter gradient column stays zero by design
(opaque equilibrium-constant / PLOG evaluators are not Dual-generic); temperature
sensitivity keeps the default channel. When the structure does not allow
attachment — energy or pressure-ODE states, the non-sharded `jac` path, uncovered
tunable parameters — the request falls back **loudly** with a warning rather than
silently degrading. The README "Adjoint gradients" section carries the recipe and
the measured speedup.

## Lowering & the rate-law protocol

```@docs
lower_to_mtk
lower_reaction
symbolic_kf
symbolic_rate
rate_constant
needs_T
needs_P
rate_param
import_from_catalyst
ParamRole
AFactor
KTemp
KValue
Plain
paramspec
body
afactor
ktemp
kvalue
plain
```

## I/O

```@docs
load_mechanism
initial_state
gas_rates
surface_rates
surface_coverages
convert_afactor
ea_to_J_per_mol
```

## Validation

```@docs
ValidationReport
validate
```
