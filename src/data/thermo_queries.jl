function _species_thermo(mech, phase, name, T)
    isfinite(T) && T > 0 || throw(DomainError(T, "temperature must be finite and positive"))
    thermo = species(mech, name; phase).thermo
    isnothing(thermo) && throw(ArgumentError("phase $phase species $name has no thermo data"))
    return thermo
end

import Base: cp

"Standard molar heat capacity in J/(mol K) at temperature T in K."
cp(mech::Mechanism, name, T::Real; phase=mech.gas_id) =
    cp_molar(_species_thermo(mech, phase, name, T), T; R=mech.gas_constant)

"Standard molar enthalpy in J/mol at temperature T in K."
enthalpy(mech::Mechanism, name, T::Real; phase=mech.gas_id) =
    h_molar(_species_thermo(mech, phase, name, T), T; R=mech.gas_constant)

"Standard molar entropy in J/(mol K) at temperature T in K."
entropy(mech::Mechanism, name, T::Real; phase=mech.gas_id) =
    s_molar(_species_thermo(mech, phase, name, T), T; R=mech.gas_constant)

"Standard molar Gibbs energy in J/mol at temperature T in K."
function gibbs(mech::Mechanism, name, T::Real; phase=mech.gas_id, pressure=nothing)
    model = _species_thermo(mech, phase, name, T)
    if model isa BulkThermo
        P = isnothing(pressure) ? nothing : Interfaces._positive(pressure,ChemUnits.press,"pressure")
        return _evaluate_handler(model.handler,T,P,nothing)
    end
    return g_molar(model, T; R=mech.gas_constant)
end
