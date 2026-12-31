# Cross-cutting data-layer aliases. Pure Julia (no MTK/unit dependency).

# Stable integer index referencing a species inside a Mechanism.
# Reactants/products/efficiencies reference species by this id (not by nested
# SpeciesData objects), avoiding duplication.
"""
    SpeciesID

Alias of `Int`: the stable integer index referencing a species inside a `Mechanism`.
Reactant/product stoichiometry and third-body efficiency maps key by this id rather
than nesting `SpeciesData` objects.
"""
const SpeciesID = Int

# Role of a species within a simulation. Valid values:
#   :dynamic         — evolved by the ODE (default)
#   :algebraic_qssa  — quasi-steady-state algebraic variable (reserved, unimplemented)
#   :constant_pool   — held at a fixed concentration
#   :bath_gas        — third-body bath gas
"""
    SpeciesRole

Alias of `Symbol` describing a species' role in a simulation: `:dynamic` (evolved by
the ODE, default), `:algebraic_qssa` (quasi-steady-state, reserved), `:constant_pool`
(held at fixed concentration), or `:bath_gas` (third-body bath).
"""
const SpeciesRole = Symbol

"Legacy molar gas constant in J/(mol K), retained for existing mechanisms."
const R_GAS = 8.314

"Avogadro constant in mol⁻¹ (exact SI value)."
const N_AVOGADRO = 6.02214076e23

"SI molar gas constant in J/(mol K), used for surface kinetics and Cantera imports."
const R_SI = 8.31446261815324

"Legacy standard-state pressure in Pa (1 bar)."
const P_STD = 1.0e5

"Default thermodynamic reference pressure of Cantera YAML species, in Pa."
const ONE_ATM = 101325.0
