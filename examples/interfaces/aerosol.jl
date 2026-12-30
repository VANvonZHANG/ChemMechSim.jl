using ChemMechSim
using ChemMechSim.Interfaces
using SciMLBase: successful_retcode

function aerosol_chemistry()
    # Synthetic A and B both have mean thermal speed 400 m/s at 298 K.
    mass = 8 * 8.31446261815324 * 298 / (π * 400^2)
    species = [
        SpeciesData(id=1, name="A", elements=Dict("X"=>1), molecular_weight=mass),
        SpeciesData(id=2, name="B", elements=Dict("Y"=>1), molecular_weight=mass),
        SpeciesData(id=3, name="AB", elements=Dict("X"=>1, "Y"=>1), molecular_weight=2mass)
    ]
    air = GasPhase(:air, Mechanism(; species, reactions=ReactionData[]))
    A, B, AB = (Gas(air, name) for name in (:A, :B, :AB))
    solid = SurfacePhase(:material, site_density=2e-6)  # mol sites/m²
    As = Adsorbate(solid, :A, composition_of=A)
    Bs = Adsorbate(solid, :B, composition_of=B)
    v = Vacancy(solid)
    chem = Interface(:ab, adjacent=(air,), surface=solid, reactions=[
        InterfaceReaction(:a_in, [A=>1, v=>1], [As=>1], Sticking(A, 0.02)),
        InterfaceReaction(:a_out, [As=>1], [A=>1, v=>1], Desorption(2.0)),
        InterfaceReaction(:b_in, [B=>1, v=>1], [Bs=>1], Sticking(B, 0.01)),
        InterfaceReaction(:b_out, [Bs=>1], [B=>1, v=>1], Desorption(1.0)),
        InterfaceReaction(:lh, [As=>1, Bs=>1], [AB=>1, v=>2], SurfaceMassAction(1e5)),
        InterfaceReaction(:er, [A=>1, Bs=>1], [AB=>1, v=>1], DirectHit(A, Bs, 0.04))
    ])
    return (; air, solid, A, B, AB, As, Bs, v, chem)
end

function aerosol()
    (; air, A, As, Bs, v, chem) = aerosol_chemistry()
    # Each size class has its own site pool. Radii are in m and counts in particles/m³.
    fine = InterfaceInstance(:fine, chem, radius=100e-9, number_density=1e11)
    coarse = InterfaceInstance(:coarse, chem, radius=500e-9, number_density=2e9)
    model = couple(air, [fine, coarse]; checks=true)
    gas_u0 = Dict("A"=>5e-7, "B"=>8e-7, "AB"=>0.0)
    u0 = initial_state(model, gas_u0; coverages=Dict(:fine=>Dict(As=>0.2, Bs=>0.3)))
    temperature = 298.0
    sol = simulate(model, (0.0, 5.0); u0, temperature, reltol=1e-10, abstol=1e-20, saveat=0.25)
    successful_retcode(sol) || error("Solve failed with $(sol.retcode)")
    return (; model, sol, temperature, A, As, Bs, v)
end

if abspath(PROGRAM_FILE) == @__FILE__
    (; model, sol, temperature, A, As, Bs) = aerosol()
    for id in (:fine, :coarse)
        d = diagnostics(model, sol.u[end], sol.t[end]; temperature, instance_id=id, gas=A)
        println(id, " final coverages A* = ", d.coverages[As], ", B* = ", d.coverages[Bs])
    end
    println("Final gas AB (mol/m³) = ", sol.u[end][state_index(extract_system(model), "AB")])
end
