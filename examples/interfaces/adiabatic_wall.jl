module AdiabaticWall

using ChemMechSim
using ChemMechSim.Interfaces
using OrdinaryDiffEq: Rodas5P
using SciMLBase: successful_retcode

"Two idealized isomers with cv = 3R and a formation energy difference of R * offset."
function wall_conversion(; offset=600.0, velocity=0.5, energy=:adiabatic)
    function isomer(id, name, formation)
        coefficients = (4.0, 0.0, 0.0, 0.0, 0.0, formation, 0.0)
        thermo = NASA7(coefficients, coefficients, 200.0, 1000.0, 3000.0)
        return SpeciesData(; id, name, thermo, elements=Dict("X"=>1))
    end
    species = [isomer(7, "A", offset), isomer(11, "B", 0.0)]
    air = GasPhase(:air, Mechanism(; species, reactions=ReactionData[]))
    A, B = Gas(air, :A), Gas(air, :B)
    step = InterfaceReaction(:convert, [A=>1], [B=>1], Uptake(A, Velocity(velocity)))
    chemistry = Interface(:conversion, adjacent=(air,), reactions=[step])
    wall = InterfaceInstance(:wall, chemistry, area_per_volume=2.0)
    model = couple(air, [wall]; energy, checks=true)
    u0 = initial_state(model, Dict("A"=>0.4, "B"=>0.0))
    sol = simulate(model, (0.0, 2.0); u0, temperature=600.0, solver=Rodas5P(),
                   reltol=1e-10, abstol=1e-13, saveat=0.05)
    successful_retcode(sol) || error("Wall conversion failed with $(sol.retcode)")
    return (; model, sol)
end

if abspath(PROGRAM_FILE) == @__FILE__
    result = wall_conversion()
    sys = extract_system(result.model)
    println("Final A (mol/m³) = ", result.sol.u[end][state_index(sys, "A")])
    println("Final temperature (K) = ", result.sol.u[end][state_index(sys, "T")])
end

end
