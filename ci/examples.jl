using Pkg

examples = [
    "bulk" => ["demos/bulk_phases", "demos/liquid_batch", "demos/bulk_kinetics", "demos/bulk_volume"],
    "mol_state" => ["demos/mol_state"],
    "reactors" => ["demos/batch_reactor", "demos/fixedT_reactor", "demos/adiabatic_reactor",
                   "demos/adiabatic_constP_reactor"],
    "ratelaw_extensibility" => ["demos/custom_ratelaw"],
    "tutorial_ignition" => ["demos/h2o2_subset"],
    "interfaces" => ["interfaces/cantera_batch", "interfaces/cantera_particles"],
]

changed = split(read(`git diff --name-only -z HEAD^1 HEAD --`, String), '\0')
selected = String[]
for (page, demos) in examples, demo in demos
    file = "examples/$demo.jl"
    if "docs/src/$page.md" in changed || file in changed
        push!(selected, file)
    end
end
if !isempty(selected)
    Pkg.instantiate()
    for file in selected
        println("Running ", file)
        Base.include(Module(), joinpath(@__DIR__, "..", file))
    end
end
