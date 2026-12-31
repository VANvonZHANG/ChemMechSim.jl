module M7Structure
using Test, ChemMechSim
const mechanisms = joinpath(@__DIR__, "..", "..", "examples", "mechanism")
const pt = joinpath(mechanisms, "ptcombust.yaml")
const ru = joinpath(mechanisms, "example_data", "ammonia-Ru-Ba-YSZ-CSM-2019.yaml")

@testset "CT4 and CT5 original files" begin
    m = load_mechanism(pt)
    @test phases(m) == ["gas", "Pt_surf"]
    @test (length(m.species), length(m.reactions)) == (32, 186)
    @test length(m.excluded["gas"]) == 139
    @test length(species(m; phase="Pt_surf")) == 11
    @test length(reactions(m; phase="Pt_surf")) == 24
    @test count(r -> r.reversible, reactions(m; phase="Pt_surf")) == 3
    @test m.surfaces["Pt_surf"].vacancy === nothing
    @test first(species(m; phase="Pt_surf")).elements == Dict("Pt"=>1)
    @test m.gas_state["T"] == 300 && m.surfaces["Pt_surf"].state["T"] == 900
    @test all(s -> endswith(s.file, "gri30.yaml"), m.gas_rows)
    gas = load_mechanism(pt; phase="gas")
    @test isempty(gas.surfaces) && gas.gas_constant == m.gas_constant == R_SI
    @test gas.reference_pressure == m.reference_pressure == 101325
    @test load_mechanism(pt; convention=:legacy).gas_constant == R_GAS
    @test load_mechanism(joinpath(mechanisms, "gri30.yaml")).gas_constant == R_GAS
    m = load_mechanism(ru; phase="Ru_surface")
    @test (length(m.species), length(m.reactions)) == (4, 0)
    d = m.surfaces["Ru_surface"]
    @test (length(d.species), length(d.reactions)) == (6, 12)
    @test d.site_density ≈ 2.6079e-5
    @test d.reactions[1].Ea ≈ 38949
    @test !haskey(m.gas_state,"X") && !haskey(d.state,"coverages")
end
end
